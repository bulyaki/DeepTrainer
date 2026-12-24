# Mac App Store build

Use an Apple silicon Mac running macOS 14 or later, Xcode command-line tools,
Rust and the project's Python 3.12 environment with the dependencies pinned in
`requirements-dev.txt`.
Run commands from the checkout. Use a dedicated external build directory for
each active build. Set `PYTHON` to the absolute path of that environment's Python.

## Local sandbox check

```sh
BUILD_ROOT="/path/to/external/build"
"$PYTHON" scripts/mac_store.py "$BUILD_ROOT"
```

The last line identifies the ad hoc signed `DeepTrainer.app`. It uses the
App Sandbox with client and server networking, user-selected files and
app-scoped bookmarks. It has no distribution identity. The hardened runtime
is enabled only for the release build, where all nested code shares one team.
The traditional disk image remains a separate target.

Run the packaged exercise with a fresh folder inside the app container. Set
`APP` to the printed application path. The default development identifier is
`com.deeptrainer.desktop`. Adjust the container path for a custom identifier.

```sh
codesign --verify --deep --strict --all-architectures "$APP"
codesign --display --entitlements - --xml "$APP"
CHECK="$HOME/Library/Containers/com.deeptrainer.desktop/Data/tmp/check-$(uuidgen)"
"$APP/Contents/MacOS/DeepTrainer" --verify "$CHECK"
cat "$CHECK/exercise.json"
```

Require a zero exit status, `complete: true` and the Store model-library and
MCP checks in the report. The exercise uses sample weights, two local HTTPS
workers and loopback research access. For interactive acceptance, open the
app, choose Documents/DeepTrainer/models with the native picker, download a
compatible model, quit, relaunch and load it again. Disconnect a removable
library volume and verify that a new download asks for access before writing.
Reconnect the volume and reselect its folder. On two machines, grant local
network access, start hosting on one, pair from the other, run inference and
quit. Check that the client and research endpoints stop responding after
revocation and quit. Record the tested OS versions and package identity.

## Signed installer

Configure the registered bundle identifier, full application and installer
identity names in the local keychain,
and a new positive integer build number. The marketing version comes from
`deeptrainer.common.VERSION`. Set `DEEPTRAINER_SAMPLE_REVIEW_SHA256` to the
approved digest from the redistribution review. Keep the profile, credentials
and review records outside the checkout.

For TestFlight, always supply a matching Mac App Store distribution profile.
The default release path requires one.

```sh
"$PYTHON" scripts/mac_store.py "$BUILD_ROOT" --release \
  --bundle-id "$BUNDLE_ID" --build "$BUILD_NUMBER" --profile "$PROFILE" \
  --application "$APPLICATION_IDENTITY" --installer "$INSTALLER_IDENTITY"
```

For a Mac App Store submission that does not use TestFlight, replace
`--profile "$PROFILE"` with `--app-store-only`. This option requires the
reviewed sandbox entitlement set and a matching application and installer
team. It omits the embedded profile and restricted application identifiers.
Do not use it if the app needs restricted capabilities. See
[Apple TN3125](https://developer.apple.com/documentation/technotes/tn3125-inside-code-signing-provisioning-profiles).

The build checks the supplied profile when present, team, certificate, entitlements, license files,
sample, source digests and signed application. It creates a component package
for /Applications and verifies the installer signer. Retain the printed package
digest and the embedded `Contents/Resources/release/inventory.json` with the
qualification records. Missing signing inputs fail the release.

For Transporter, select the signed `.pkg` printed by the build. The ad hoc
sandbox test app is only for local testing. Confirm the app record matches the
bundle identifier and the build number is unused before delivery.

Separately validate the installer with Apple's submission tools, review third-party
distribution terms, complete the privacy declarations and set the price to **Free**
in App Store Connect. No command here uploads or publishes a build.

Apple references cover [app sandboxing](https://developer.apple.com/documentation/security/app-sandbox),
[provisioning profiles](https://developer.apple.com/documentation/technotes/tn3125-inside-code-signing-provisioning-profiles)
and [Mac software packaging](https://developer.apple.com/documentation/xcode/packaging-mac-software-for-distribution).
