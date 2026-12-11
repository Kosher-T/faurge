# Platform differences registry

This registry lists platform-specific behavior that shared values can't absorb. Adapter names and method names are proposed `[ASSUMPTION]`. Verification isn't claimed. Unknown and unavailable and incompatible and not tested and `[ASSUMPTION]` status remains honest. Every layer has one adapter and one startup selection point; callers don't branch on OS.

## Routing and renderer process and audio backend

macOS uses CoreAudio `[ASSUMPTION]`, renderer isolation, service transport, microphone permission, native window, output and input routing, device hotplug, restart, recovery. Windows uses WASAPI, renderer isolation, service transport, permission, window, output and input routing, device hotplug, restart, recovery, elevation policy. Linux uses PipeWire, renderer isolation, service transport, permission, session, output and input routing, device hotplug, restart, recovery, Pop!_OS and desktop and service and sandbox and portal policy.

Renderer adapters expose `macOSPlatformHandler`, `windowsPlatformHandler`, `linuxPlatformHandler`; `routePlatform`. UI shell uses `routePlatform`. Shared test verifies renderer and disconnect and restart and permission and route and output and source and target and diagnostic and recovery and renderer-frozen and renderer-overloaded scenarios.

## Notifications and tray and persistent indicator and hidden window

macOS uses menu-bar and Notification Center and notification permission and tray and hide and reopen and persistent indicator. Windows uses system tray and notification area and toast and permission and persistent indicator and hidden-window. Linux uses StatusNotifier and AppIndicator and notification daemon and portal and session and persistent indicator and hidden-window `[ASSUMPTION]`.

Adapters expose `showNotification`, `createTray`, `setTrayState`, `setTrayMenu`, `setCaptureIndicator`, `setJobIndicator`, `hideWindow`, `showWindow`, `panic`. Same names on every OS. Required menu and states and safety and `Global Panic`, `Stop Audio`, `Pause Fabian`, `Open FAURGE`, `Quit Everything`, failure and recovery test.

## Global shortcut registration and in-app and tray fallback

macOS restricts OS-wide shortcuts and requires permission and checks conflicts and secure input and full-screen restrictions; menu accelerator and in-app and tray remain. Windows registers OS-wide shortcuts and checks conflicts and privilege and secure desktop and hidden-window; in-app and tray remain. Linux uses Wayland portal and compositor permission and X11 and desktop and session restrictions and hidden-window; in-app and tray remain `[ASSUMPTION]`.

Adapters expose `registerGlobalShortcut`, `unregisterGlobalShortcut`, `getGlobalShortcutStatus`, `registerAppShortcut`, `registerTrayShortcut`, `triggerGlobalPanic`. Shared test covers `Global Panic`, hidden-window, renderer-frozen, renderer-overloaded, OS-wide-unavailable, OS-wide-disabled, OS-wide-failed, Wayland and macOS and Windows.

## Packaging and installer and update and removal and repair and recovery

macOS packaging can use DMG and PKG `[ASSUMPTION]`; app bundle and Developer ID and hardened runtime and entitlements and notarization and Gatekeeper and checksum and signature and update and removal and recovery. Windows packaging can use NSIS and MSI and appx `[ASSUMPTION]`; Authenticode and certificate and SmartScreen and standard window and checksum and signature and update and removal and repair and recovery. Linux packaging can use AppImage and deb and rpm `[ASSUMPTION]`; package and repository and checksum and signature and verification and desktop and MIME and service and permission and sandbox and update and removal and recovery.

Adapters expose `package`, `sign`, `verify`, `notarize`, `staple`, `install`, `uninstall`, `repair`, `remove`, `update`, `checkUpdate`, `removeDependency`. Shared test verifies build and verify and install and launch and permission and offline and removal and shared dependency and update and rollback and repair `[ASSUMPTION]`.

## Permission prompts and secure input and output and microphone and file and renderer

macOS checks microphone and file and output and accessibility and secure-input and input-monitoring and Gatekeeper and permission and recovery. Windows checks microphone and device and privacy and renderer and file and output and permission and elevation and secure-desktop and recovery. Linux checks PipeWire and portal and session and device and microphone and output and permission and service and sandbox and distribution and recovery.

Adapters expose `requestMicrophone`, `requestFile`, `requestOutput`, `requestPermission`, `openPermissionSettings`, `getPermissionState`, `recoverPermission`. Shared test verifies permission granted and denied and unavailable and revoked and restart and recovery and no silent route and no silent volume changes.

## Paths and storage and cache and temp and runtime and output and module and recipe and references and checkpoint and restore and backup and logs and diagnostic and session

macOS stores user data in Application Support; caches in Caches; temp in tmp; logs and state and session and output and module and model and recipe and reference and checkpoint and restore and backup and diagnostic and renderer files in per-user locations `[ASSUMPTION]`. Windows stores user data in AppData and LocalAppData and Roaming; temp and Program Files `[ASSUMPTION]`; cache and logs and state and session and output and module and model and recipe and reference and checkpoint and restore and backup and diagnostic and renderer files in per-user locations `[ASSUMPTION]`. Linux uses XDG data and cache and config and state and runtime and temp and home and output and module and model and recipe and reference and checkpoint and restore and backup and logs and diagnostic and session and renderer `[ASSUMPTION]`.

Adapters expose `getUserDataDirectory`, `getCacheDirectory`, `getTempDirectory`, `getRuntimeDirectory`, `getLogDirectory`, `getStateDirectory`, `getOutputDirectory`, `getModuleDirectory`, `getModelDirectory`, `getRecipeDirectory`, `getReferenceDirectory`, `getCheckpointDirectory`. Shared test verifies permissions and removable and disk full and corrupt and migration and backup and restore and removing and shared cache and no scattered path.

## Process and service and module worker and sandbox and privilege and restart and recovery and lifecycle

macOS can use launchd and XPC `[ASSUMPTION]`; worker and renderer and Fabian and engine and module and sandbox and restart and shutdown and recovery. Windows can use Windows Service and Job Object `[ASSUMPTION]`; worker and renderer and Fabian and engine and module and sandbox and restart and shutdown and recovery and elevation. Linux can use systemd and D-Bus and sandbox and seccomp `[ASSUMPTION]`; Flatpak and Snap and AppImage and worker and renderer and Fabian and engine and module and restart and shutdown and recovery `[ASSUMPTION]`.

Adapters expose `start`, `attach`, `stop`, `restart`, `detach`, `reattach`, `spawnWorker`, `stopWorker`, `sandboxWorker`, `grantPermission`, `revokePermission`. Shared test verifies `ServiceLifecycle`, reconnect and resync and stale command and renderer and Fabian and engine and module and job and restart and recovery and no hidden and no permission escalation.

## Audio device and format and output and route and output policy and output mute and output volume

macOS checks output and input and microphone and renderer and output-policy and output-mute and output-volume and route and device and sample rate and buffer and format and Live and Workbench and `Global Panic` and `Stop Audio`. Windows checks output and input and microphone and renderer and output-policy and output-mute and output-volume and route and device and sample rate and buffer and format and Live and Workbench and `Global Panic` and `Stop Audio`. Linux checks output and input and microphone and renderer and output-policy and output-mute and output-volume and route and device and sample rate and buffer and format and Live and Workbench and `Global Panic` and `Stop Audio`.

Adapters expose `listInputs`, `listOutputs`, `getFormat`, `setFormat`, `setInput`, `setOutput`, `route`, `recoverDevice`, `onDeviceChange`. Shared test verifies device loss and hotplug and format and sample-rate and buffer and output and input and renderer and route and recovery.

## Code signing and verification and trust and license and attribution and revocation and emergency disable and compatibility

macOS verifies Developer ID and notarization and checksum and signature and publisher and revocation and license and attribution and verified catalog and sandbox `[ASSUMPTION]`. Windows verifies Authenticode and checksum and signature and publisher and revocation and license and attribution and verified catalog and sandbox `[ASSUMPTION]`. Linux verifies package checksum and signature and repository and publisher and revocation and license and attribution and verified catalog and sandbox `[ASSUMPTION]`.

Adapters expose `verifyChecksum`, `verifySignature`, `verifyPublisher`, `verifyCatalog`, `getLicense`, `getAttribution`, `checkRevocation`, `checkCompatibility`. Shared test requires checksum and signature and publisher and verification state and owner-signed catalog and no third-party and no unsigned and no incompatible and no silently unsafe.

No em dash.
