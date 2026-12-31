# Play Integrity & Key Attestation

<p align="center">
  <img src="assets/play-integrity-samsung.png" alt="Play Integrity API Checker passing MEETS_BASIC_INTEGRITY, MEETS_DEVICE_INTEGRITY, and MEETS_STRONG_INTEGRITY on Samsung Galaxy S23+" width="320" />
</p>

By default, key attestation uses the public AOSP software test keybox (`tools/macos/aosp-keybox.xml`), which chains to the AOSP test root. To pass your own authorized `keybox.xml`:

## macOS (Apple Silicon)

```sh
# Bake your keybox into the ready stealth hostlinkd snapshot, then launch:
./tools/setup-macos.sh --keybox /path/to/your-keybox.xml
./tools/macos/run-with-viewer.sh

# Or re-bake an existing checkout without re-running full setup:
./tools/setup-hostlinkd.sh --keybox /path/to/your-keybox.xml

# Or cold-boot directly from disk (bypassing the ready snapshot):
./tools/macos/run-with-viewer.sh --fresh --keybox /path/to/your-keybox.xml
```

## Linux (`x86_64` Docker)

```sh
# Bake your keybox into the ready snapshot, then launch:
./tools/setup-linux.sh --keybox /path/to/your-keybox.xml
docker compose up -d
```

*(The script writes the path to `.env`, and Compose mounts the file into the container. The file must be readable for your user, or `DM2Q_UID`.)*
