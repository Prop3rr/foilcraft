; Foilcraft - Inno Setup installer script
; Packages the PyInstaller onedir output in dist\Foilcraft\ into a single
; compressed dist\Foilcraft_Setup.exe with Desktop and Start Menu shortcuts.
;
; Build steps:
;   1. python build_exe.py
;   2. iscc installer.iss
; (or open installer.iss in Inno Setup Compiler and press F9)

#define MyAppName "Foilcraft"
#define MyAppVersion "1.1.0"
#define MyAppPublisher "Foilcraft"
#define MyAppExeName "Foilcraft.exe"
#define MyAppDir "dist\Foilcraft"

[Setup]
AppId={{B7E4C2A9-3F6D-4E8B-9C1A-5D2F6A7B8C90}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=dist
OutputBaseFilename=Foilcraft_Setup
SetupIconFile=assets\branding\foilcraft.ico
WizardImageFile=assets\branding\wizard_large.bmp
WizardSmallImageFile=assets\branding\wizard_small.bmp
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=4
WizardStyle=modern
; The application writes its user database/settings to %LOCALAPPDATA%\Foilcraft,
; so the install folder itself only needs read access.
MinVersion=10.0

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: checkedonce
Name: "startmenuicon"; Description: "Create a Start Menu shortcut"; GroupDescription: "{cm:AdditionalIcons}"; Flags: checkedonce

[Files]
Source: "{#MyAppDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Comment: "Foilcraft airfoil analysis suite"; Tasks: startmenuicon
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Comment: "Foilcraft airfoil analysis suite"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent

; User data in %LOCALAPPDATA%\Foilcraft (custom airfoils, polars, settings,
; exports) is intentionally left in place when uninstalling.
