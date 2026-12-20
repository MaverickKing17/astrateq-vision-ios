# Astrateq Vision iOS

Privacy-first native iOS driver-awareness and fatigue-monitoring prototype built with SwiftUI, AVFoundation, and Google MediaPipe Tasks Vision. Camera frames and face landmarks are processed on-device; the project does not intentionally persist camera frames.

## Build prerequisites

- Xcode with an iOS 17+ SDK
- XcodeGen
- Network access during the first build to retrieve the pinned MediaPipe Face Landmarker model

## Prepare the model asset

The model is downloaded from Google's official MediaPipe model storage and SHA-256 verified before it is added to the app bundle:

```bash
bash scripts/prepare_assets.sh
```

Run this before `xcodegen generate` when building locally. Codemagic and GitHub Actions run this preparation step automatically. The downloaded model is intentionally not committed to the repository.

## Generate and build

```bash
xcodegen generate
xcodebuild -resolvePackageDependencies -project AstrateqVision.xcodeproj
xcodebuild build -project AstrateqVision.xcodeproj -scheme AstrateqVision -destination 'generic/platform=iOS Simulator' ARCHS=arm64 ONLY_ACTIVE_ARCH=YES 'EXCLUDED_ARCHS[sdk=iphonesimulator*]=x86_64' CODE_SIGNING_ALLOWED=NO
```

The simulator workflow targets Apple Silicon simulator architecture because the current MediaPipe binary package does not provide an Intel simulator slice.

## Important testing distinction

A successful `.app` artifact built for `iPhoneSimulator` runs in an iOS Simulator on a Mac; it cannot be installed directly on a physical iPhone. A physical-device build requires an iOS device destination and appropriate Apple signing/provisioning. A successful compile is not evidence that camera permissions, live face detection, fatigue classification, or alert behavior have been validated on hardware.

## Alert sounds

Drowsiness and microsleep alert tones are synthesized into PCM buffers at startup, so no untracked CAF audio files are required.
