package com.almuqri.app;

import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

import android.util.Base64;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import com.google.android.play.core.assetpacks.AssetPackLocation;
import com.google.android.play.core.assetpacks.AssetPackManager;
import com.google.android.play.core.assetpacks.AssetPackManagerFactory;
import com.google.android.play.core.assetpacks.AssetPackState;
import com.google.android.play.core.assetpacks.AssetPackStateUpdateListener;
import com.google.android.play.core.assetpacks.model.AssetPackStatus;

/**
 * Native ONNX Runtime bridge for the recitation model. Runs on all CPU cores
 * with optimized int8 kernels — far faster than the single-thread WASM engine
 * used before. The model is memory-mapped straight out of the install-time
 * asset pack, so the weights never sit in the Java heap and are never stored
 * twice. Scoring/decoding stays in JS; this returns the collapsed phoneme ids.
 */
@CapacitorPlugin(name = "MuqriNative")
public class MuqriNativePlugin extends Plugin {

    // Model ships in the install-time asset pack "model_pack" -> its assets are
    // merged into the normal AssetManager namespace at assets/model/...
    private static final String ASSET_MODEL = "model/muaalem.onnx";
    private static final String MODEL_PACK = "model_pack";  // install-time (the model)
    private static final String AUDIO_PACK = "audio_pack";  // on-demand (word-by-word)
    // Fixed audio window the model expects (samples @ 16 kHz). 4s window.
    private static final int N = 64000;

    private OrtEnvironment env;
    private OrtSession session;

    // Capacitor runs plugin methods on ONE background thread, so the four
    // windows the JS layer launches with Promise.all were executing one after
    // another -- visible in logcat as every "infer" line sharing a thread id.
    // ORT sessions are safe to Run concurrently, so give them a real pool and
    // let a long phrase actually cost one window instead of four.
    //
    // TWO, not three. Measured on an S10 (8 cores): a 3-thread pool with
    // intra_op=4 puts 12 compute threads on 8 cores, and logcat showed the
    // windows finishing 2.5s apart in a staircase (2.2s / 4.6s / 7.1s / 7.4s)
    // instead of together -- they were preempting each other, not running in
    // parallel. 2 x 3 = 6 threads leaves headroom for the audio and UI threads.
    private static final java.util.concurrent.ExecutorService INFER_POOL =
            java.util.concurrent.Executors.newFixedThreadPool(2, r -> {
                Thread t = new Thread(r, "muqri-infer");
                t.setPriority(Thread.NORM_PRIORITY + 1);
                return t;
            });

    private synchronized void ensureSession() throws Exception {
        if (session != null) return;
        env = OrtEnvironment.getEnvironment();

        // An install-time asset pack is ALREADY a real directory on disk, so the
        // model can be opened where it lies. Copying it into filesDir first --
        // which is what this used to do -- meant every user carried the 838 MB
        // model twice and waited ~2 minutes on first launch for the copy. Use
        // the pack path when it is available, and delete any copy left behind
        // by an older version to give that space back.
        String modelPath = null;
        try {
            AssetPackLocation loc = apm().getPackLocation(MODEL_PACK);
            if (loc != null && loc.assetsPath() != null) {
                File f = new File(loc.assetsPath(), ASSET_MODEL);
                if (f.length() > 0) modelPath = f.getAbsolutePath();
            }
        } catch (Exception ignored) { /* fall through to the copy below */ }

        File out = new File(getContext().getFilesDir(), "muaalem.onnx");
        if (modelPath != null) {
            if (out.exists()) out.delete();          // reclaim the old duplicate
        } else {
            // No pack location (sideloaded APK, or a delivery mode that does not
            // expose a path): fall back to the copy so the app still runs.
            long assetLen = assetLength(ASSET_MODEL);
            if (!out.exists() || out.length() != assetLen) {
                copyAsset(ASSET_MODEL, out);
            }
            modelPath = out.getAbsolutePath();
        }

        // createSession(path, ...) memory-maps the weights -> low RAM footprint.
        long t0 = android.os.SystemClock.elapsedRealtime();
        session = env.createSession(modelPath, sessionOptions());
        android.util.Log.i("MuqriPerf", "session ready in "
                + (android.os.SystemClock.elapsedRealtime() - t0) + " ms from " + modelPath);
    }

    private OrtSession.SessionOptions sessionOptions() throws Exception {
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        // Four, not availableProcessors(). A phone reports 8 cores but half are
        // little ones, and an op spread across them runs at the speed of the
        // slowest. The JS side also decodes up to four 4-second windows
        // concurrently, so asking each session for every core oversubscribes
        // the CPU and they fight each other. Measured on desktop: forcing high
        // thread counts made this model slower, not faster.
        int cores = Math.min(3, Math.max(2,
                Runtime.getRuntime().availableProcessors()));
        opts.setIntraOpNumThreads(cores);
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);

        // XNNPACK. The old comment here said this EP could not run the model
        // because of its ConvInteger nodes -- true of the FIRST export, and
        // false ever since it was re-quantized MatMul-only. A node census of
        // the shipped model: ConvInteger 0, MatMulInteger 210, Conv 74 (fp32
        // on purpose). So the reason to avoid XNNPACK stopped existing months
        // ago and the app has been on the plain CPU provider the whole time.
        //
        // Wrapped in try/catch and NOT fatal: if a device's runtime lacks the
        // EP, the session still builds on the CPU provider. Losing speed is
        // acceptable; failing to load the model is not.
        try {
            java.util.Map<String, String> xnn = new HashMap<>();
            xnn.put("intra_op_num_threads", String.valueOf(cores));
            opts.addXnnpack(xnn);
            android.util.Log.i("MuqriPerf", "XNNPACK enabled, " + cores + " threads");
        } catch (Throwable t) {
            android.util.Log.w("MuqriPerf", "XNNPACK unavailable, using CPU EP: " + t);
        }
        return opts;
    }

    // QARI AL-QURAN'S LETTER SCORER (www/scorer.js) reads the full log-probs of
    // its own model, amk_v18_int8 (336 MB), not collapsed ids. From 1.2 it is
    // the model the install-time pack carries (muaalem left the pack). Read
    // where it lies, as muaalem was; a sideloaded APK falls back to a copy in
    // filesDir, and a development build to a copy pushed over USB into the
    // external files folder (Android/data/<app id>/files/).
    private static final String AMK_MODEL = "amk-qari-quran-v18-int8.onnx";
    private static final String ASSET_AMK = "model/" + AMK_MODEL;
    private OrtSession amkSession;
    private long amkLoadMs = -1;

    private synchronized void ensureAmkSession() throws Exception {
        if (amkSession != null) return;
        if (env == null) env = OrtEnvironment.getEnvironment();
        // An older version may have copied muaalem (838 MB) into filesDir;
        // nothing reads it any more.
        File oldCopy = new File(getContext().getFilesDir(), "muaalem.onnx");
        if (oldCopy.exists()) oldCopy.delete();
        String path = null;
        try {
            AssetPackLocation loc = apm().getPackLocation(MODEL_PACK);
            if (loc != null && loc.assetsPath() != null) {
                File f = new File(loc.assetsPath(), ASSET_AMK);
                if (f.length() > 0) path = f.getAbsolutePath();
            }
        } catch (Exception ignored) { /* fall through */ }
        if (path == null) {
            File dev = new File(getContext().getExternalFilesDir(null), AMK_MODEL);
            if (dev.length() > 0) path = dev.getAbsolutePath();
        }
        if (path == null) {
            File out = new File(getContext().getFilesDir(), AMK_MODEL);
            long assetLen = assetLength(ASSET_AMK);
            if (!out.exists() || out.length() != assetLen) copyAsset(ASSET_AMK, out);
            path = out.getAbsolutePath();
        }
        long t0 = android.os.SystemClock.elapsedRealtime();
        amkSession = env.createSession(path, sessionOptions());
        amkLoadMs = android.os.SystemClock.elapsedRealtime() - t0;
        android.util.Log.i("MuqriPerf", "amk session ready in " + amkLoadMs + " ms from " + path);
    }

    private long assetLength(String name) throws Exception {
        try (android.content.res.AssetFileDescriptor fd =
                     getContext().getAssets().openFd(name)) {
            return fd.getLength();
        } catch (Exception e) {
            // openFd fails on compressed assets; fall back to streaming count.
            try (InputStream is = getContext().getAssets().open(name)) {
                long total = 0; byte[] b = new byte[1 << 16]; int r;
                while ((r = is.read(b)) > 0) total += r;
                return total;
            }
        }
    }

    private void copyAsset(String name, File dst) throws Exception {
        try (InputStream is = getContext().getAssets().open(name);
             OutputStream os = new FileOutputStream(dst)) {
            byte[] buf = new byte[1 << 16]; int r;
            while ((r = is.read(buf)) > 0) os.write(buf, 0, r);
            os.flush();
        }
    }

    // ---- Reference-audio downloads (native HTTP bypasses WebView CORS) ----
    // Every supported reciter is served as /quran/<slug>/SSSAAA.mp3 on the same
    // CDN, so the slug is the only thing that varies. Each gets its own folder
    // under filesDir so switching reciters never mixes two voices together.
    // The method names keep their "husary" spelling for JS compatibility.

    /** Whitelist: only [A-Za-z] slugs, so a call can never escape filesDir. */
    private String reciterOf(PluginCall call) {
        String r = call.getString("reciter", "husary");
        if (r == null || !r.matches("[A-Za-z]+")) r = "husary";
        return r;
    }

    private File husaryDir(String reciter) {
        // "husary" keeps its original folder name so audio downloaded by
        // earlier versions is still found after upgrading.
        File d = new File(getContext().getFilesDir(), reciter);
        if (!d.exists()) d.mkdirs();
        return d;
    }

    /** Version shown on the About screen. Read from the installed package so it
     *  can never drift from build.gradle the way a hardcoded string would. */
    @PluginMethod
    public void appInfo(PluginCall call) {
        JSObject r = new JSObject();
        try {
            android.content.pm.PackageInfo p = getContext().getPackageManager()
                    .getPackageInfo(getContext().getPackageName(), 0);
            long code = (android.os.Build.VERSION.SDK_INT >= 28)
                    ? p.getLongVersionCode() : (long) p.versionCode;
            r.put("version", p.versionName).put("build", code);
        } catch (Exception e) {
            r.put("version", "").put("build", 0);   // About just omits the line
        }
        call.resolve(r);
    }

    /** Report the folder a reciter's downloaded mp3s live in (for convertFileSrc). */
    @PluginMethod
    public void getHusaryDir(PluginCall call) {
        call.resolve(new JSObject().put("dir", husaryDir(reciterOf(call)).getAbsolutePath()));
    }

    /** How many ayat of a surah are already downloaded for this reciter. */
    @PluginMethod
    public void husaryStatus(PluginCall call) {
        int sura = call.getInt("sura", 0), total = call.getInt("count", 0);
        File d = husaryDir(reciterOf(call)); int have = 0;
        for (int a = 1; a <= total; a++)
            if (new File(d, String.format("%03d%03d.mp3", sura, a)).length() > 0) have++;
        call.resolve(new JSObject().put("have", have).put("total", total)
                .put("dir", d.getAbsolutePath()).put("done", total > 0 && have >= total));
    }

    /** Of the given ayat, report which are not yet on disk for this reciter.
     *  Lets the UI ask "this page or the whole surah?" only when something is
     *  actually missing. */
    @PluginMethod
    public void ayatStatus(PluginCall call) {
        int sura = call.getInt("sura", 0);
        JSArray want = call.getArray("ayat");
        File d = husaryDir(reciterOf(call));
        JSArray missing = new JSArray();
        try {
            for (Object o : want.toList()) {
                int a = (o instanceof Number) ? ((Number) o).intValue()
                                              : Integer.parseInt(String.valueOf(o));
                if (new File(d, String.format("%03d%03d.mp3", sura, a)).length() <= 0)
                    missing.put(a);
            }
        } catch (Exception e) {
            call.reject("bad ayat list: " + e.getMessage());
            return;
        }
        call.resolve(new JSObject().put("missing", missing)
                .put("dir", d.getAbsolutePath()));
    }

    /** Download one ayah's mp3 for the chosen reciter to internal storage. */
    @PluginMethod
    public void downloadHusaryAyah(PluginCall call) {
        int sura = call.getInt("sura", 0), aya = call.getInt("aya", 0);
        String reciter = reciterOf(call);
        File f = new File(husaryDir(reciter), String.format("%03d%03d.mp3", sura, aya));
        if (f.length() > 0) { call.resolve(new JSObject().put("ok", true).put("cached", true)); return; }
        java.net.HttpURLConnection c = null;
        try {
            String url = "https://audio-cdn.tarteel.ai/quran/" + reciter + "/"
                    + String.format("%03d%03d.mp3", sura, aya);
            c = (java.net.HttpURLConnection) new java.net.URL(url).openConnection();
            c.setConnectTimeout(15000); c.setReadTimeout(30000);
            int code = c.getResponseCode();
            if (code != 200) { call.reject("http " + code); return; }
            File tmp = new File(f.getParentFile(), f.getName() + ".part");
            try (InputStream is = c.getInputStream(); OutputStream os = new FileOutputStream(tmp)) {
                byte[] b = new byte[1 << 15]; int r;
                while ((r = is.read(b)) > 0) os.write(b, 0, r);
            }
            if (!tmp.renameTo(f)) { tmp.delete(); call.reject("save failed"); return; }
            call.resolve(new JSObject().put("ok", true));
        } catch (Exception e) {
            call.reject("dl failed: " + e.getMessage());
        } finally {
            if (c != null) c.disconnect();
        }
    }

    // ---- Play Asset Delivery: on-demand word-by-word audio pack ----
    private AssetPackManager apm() { return AssetPackManagerFactory.getInstance(getContext()); }

    /** If the audio pack is already downloaded, return its assets folder path. */
    @PluginMethod
    public void audioPackLocation(PluginCall call) {
        AssetPackLocation loc = apm().getPackLocation(AUDIO_PACK);
        JSObject o = new JSObject();
        if (loc != null && loc.assetsPath() != null) o.put("ready", true).put("path", loc.assetsPath());
        else o.put("ready", false);
        call.resolve(o);
    }

    /** Download the on-demand audio pack (if needed), emitting 'assetProgress'. */
    @PluginMethod
    public void ensureAudioPack(final PluginCall call) {
        final AssetPackManager m = apm();
        AssetPackLocation loc = m.getPackLocation(AUDIO_PACK);
        if (loc != null && loc.assetsPath() != null) {
            call.resolve(new JSObject().put("ready", true).put("path", loc.assetsPath()));
            return;
        }
        final boolean[] done = {false};
        AssetPackStateUpdateListener listener = new AssetPackStateUpdateListener() {
            @Override public void onStateUpdate(AssetPackState state) {
                if (!AUDIO_PACK.equals(state.name())) return;
                switch (state.status()) {
                    case AssetPackStatus.COMPLETED:
                        if (done[0]) return; done[0] = true;
                        m.unregisterListener(this);
                        AssetPackLocation l = m.getPackLocation(AUDIO_PACK);
                        call.resolve(new JSObject().put("ready", true)
                                .put("path", l != null ? l.assetsPath() : ""));
                        break;
                    case AssetPackStatus.FAILED:
                        if (done[0]) return; done[0] = true;
                        m.unregisterListener(this);
                        call.reject("audio pack failed: " + state.errorCode());
                        break;
                    case AssetPackStatus.REQUIRES_USER_CONFIRMATION:
                        if (getActivity() != null) m.showConfirmationDialog(getActivity());
                        break;
                    case AssetPackStatus.DOWNLOADING:
                    case AssetPackStatus.TRANSFERRING:
                        notifyListeners("assetProgress", new JSObject()
                                .put("done", state.bytesDownloaded())
                                .put("total", state.totalBytesToDownload()));
                        break;
                    default:
                        break;
                }
            }
        };
        m.registerListener(listener);
        m.fetch(Collections.singletonList(AUDIO_PACK));
    }

    /** Load/warm the model so the first recitation isn't slowed by init. */
    @PluginMethod
    public void load(PluginCall call) {
        try {
            ensureSession();
            call.resolve(new JSObject().put("ready", true));
        } catch (Exception e) {
            call.reject("load failed: " + e.getMessage(), e);
        }
    }

    /**
     * Run inference. Input: { audio: base64(Float32 little-endian PCM @16k) }.
     * Output: { ids: [int,...] } — CTC-collapsed non-blank phoneme ids.
     */
    @PluginMethod
    public void infer(PluginCall call) {
        // Off the Capacitor thread immediately -- see INFER_POOL above.
        INFER_POOL.execute(() -> inferOnPool(call));
    }

    private void inferOnPool(PluginCall call) {
        OnnxTensor tensor = null;
        OrtSession.Result res = null;
        try {
            ensureSession();
            byte[] raw = Base64.decode(call.getString("audio", ""), Base64.DEFAULT);
            FloatBuffer src = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
            float[] in = new float[N];
            int n = Math.min(src.remaining(), N);
            src.get(in, 0, n);                       // rest stays zero-padded

            tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(in), new long[]{ N });
            Map<String, OnnxTensor> inputs = Collections.singletonMap("audio", tensor);
            long tRun = android.os.SystemClock.elapsedRealtime();
            res = session.run(inputs);
            android.util.Log.i("MuqriPerf", "infer "
                    + (android.os.SystemClock.elapsedRealtime() - tRun) + " ms");

            float[][][] logits = (float[][][]) res.get("logits_phonemes").get().getValue();
            float[][] frames = logits[0];            // [frames][classes]
            int total = frames.length;

            // Decode ONLY the frames covering the real audio; the zero-padding
            // frames otherwise decode into trailing garbage phonemes that wreck
            // the edit-distance scoring. valid = real samples before padding.
            int valid = call.getInt("valid", N);
            int vf = Math.round(valid * (float) total / (float) N);
            if (vf < 1) vf = 1;
            if (vf > total) vf = total;

            JSArray ids = new JSArray();
            int prev = 0;
            for (int fi = 0; fi < vf; fi++) {
                float[] row = frames[fi];
                int best = 0; float bv = row[0];
                for (int c = 1; c < row.length; c++) if (row[c] > bv) { bv = row[c]; best = c; }
                if (best == 0) { prev = 0; continue; } // blank
                if (best == prev) continue;            // collapse repeats
                ids.put(best);
                prev = best;
            }
            call.resolve(new JSObject().put("ids", ids));
        } catch (Exception e) {
            call.reject("infer failed: " + e.getMessage(), e);
        } finally {
            if (res != null) res.close();
            if (tensor != null) tensor.close();
        }
    }

    /**
     * amk_v18_int8's log-probs for one stretch of audio, for the letter scorer.
     * Input: { audio: base64(Float32 little-endian PCM @16k) }, any length.
     * Output: { lp: base64(Float32 little-endian, frames x classes), frames,
     * classes, ms (this run), loadMs (the session's load) }.
     */
    @PluginMethod
    public void logProbs(PluginCall call) {
        INFER_POOL.execute(() -> logProbsOnPool(call));
    }

    private void logProbsOnPool(PluginCall call) {
        OnnxTensor tensor = null;
        OrtSession.Result res = null;
        try {
            ensureAmkSession();
            byte[] raw = Base64.decode(call.getString("audio", ""), Base64.DEFAULT);
            FloatBuffer src = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
            int n = src.remaining();
            float[] in = new float[n];
            src.get(in);
            tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(in), new long[]{ 1, n });
            long tRun = android.os.SystemClock.elapsedRealtime();
            res = amkSession.run(Collections.singletonMap("waveform", tensor));
            long ms = android.os.SystemClock.elapsedRealtime() - tRun;
            android.util.Log.i("MuqriPerf", "amk " + n + " samples in " + ms + " ms");

            float[][] lp = ((float[][][]) res.get("log_probs").get().getValue())[0];
            int frames = lp.length, classes = frames > 0 ? lp[0].length : 0;
            ByteBuffer out = ByteBuffer.allocate(frames * classes * 4).order(ByteOrder.LITTLE_ENDIAN);
            for (float[] row : lp) for (float v : row) out.putFloat(v);
            call.resolve(new JSObject()
                    .put("lp", Base64.encodeToString(out.array(), Base64.NO_WRAP))
                    .put("frames", frames).put("classes", classes)
                    .put("ms", ms).put("loadMs", amkLoadMs));
        } catch (Exception e) {
            call.reject("logProbs failed: " + e.getMessage(), e);
        } finally {
            if (res != null) res.close();
            if (tensor != null) tensor.close();
        }
    }
}
