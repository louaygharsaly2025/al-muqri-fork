; Inno Setup script for AL-MUQRI (المقرئ)
;
; Produces ONE file the user runs: dist\al-muqri-setup.exe (~40 MB).
;
;   1. build_exe.bat          -> dist\al-muqri\   (the onedir bundle)
;   2. iscc installer\al-muqri.iss -> dist\al-muqri-setup.exe
;
; The 2.4 GB pronunciation model is NOT in here. The app downloads it once on
; the first launch that needs it (model_fetch.py) and is fully offline after
; that. Putting it in the installer would mean a 2.5 GB download before the
; user can even see the app, and a GitHub release asset caps at 2 GB anyway.
;
; For an offline/USB build that carries the model, set MODEL_STAGE=1 before
; build_exe.bat and pass /DWITHMODEL to iscc.

#define AppName      "Al-Muqri"
#define AppNameAr    "المقرئ"
#define AppVersion   "1.0"
#define AppPublisher "Ahmed Muzher Khalaf"
#define AppURL       "https://github.com/nandxorandor/al-muqri"
#define AppExe       "al-muqri.exe"
#define SrcDir       "..\dist\al-muqri"

[Setup]
AppId={{7B2C9E14-4A6D-4F0B-9C3E-1D5A8F2B6C90}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
; Per-user install by default: no UAC prompt, and the app can write the
; downloaded model next to itself without needing admin rights. That second
; point is not cosmetic -- a Program Files install would make the first-run
; download fail for a standard user.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist
OutputBaseFilename=al-muqri-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes
ArchitecturesInstallIn64BitMode=x64compatible
ArchitecturesAllowed=x64compatible
UninstallDisplayName={#AppName} {#AppNameAr}
; ~2.4 GB model + the bundle itself; warn early rather than fail at first run.
ExtraDiskSpaceRequired=2600000000

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "arabic";  MessagesFile: "compiler:Languages\Arabic.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; \
  GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SrcDir}\*"; DestDir: "{app}"; \
  Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}";            Filename: "{app}\{#AppExe}"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}";      Filename: "{app}\{#AppExe}"; \
  Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; \
  Description: "{cm:LaunchProgram,{#AppName}}"; \
  Flags: nowait postinstall skipifsilent

[UninstallDelete]
; The downloaded model and anything the app wrote beside itself. Without this
; the uninstaller leaves 2.4 GB behind and the user never finds it.
Type: files;      Name: "{app}\muaalem.fp32.onnx"
Type: files;      Name: "{app}\muaalem.fp32.onnx.data"
Type: files;      Name: "{app}\muaalem.fp32.onnx.part"
Type: files;      Name: "{app}\muaalem.fp32.onnx.data.part"
Type: filesandordirs; Name: "{app}\__pycache__"

[Messages]
english.WelcomeLabel2=This will install {#AppName} on your computer.%n%nThe pronunciation model is about 2.3 GB and is downloaded the first time you use it. After that the app works completely offline.
