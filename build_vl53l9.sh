#!/bin/zsh
# Builds libvl53l9_macos.dylib (cx3-spider USB bridge + ST VL53L9 driver + transform lib).
set -e
SDK_ROOT="/Users/swapnilsayansaha/Desktop/lerobot/vl53l9-nucleo-n657-fmw-1.1.1"
STAB_ROOT="$(cd "$(dirname "$0")" && pwd)"
clang -O2 -shared -fPIC -ftrivial-auto-var-init=zero -DVL53L9_TRANSFORM_LIGHT=0 \
  -I/opt/homebrew/opt/libusb/include/libusb-1.0 \
  -I"$SDK_ROOT/drivers/vl53l9" -I"$SDK_ROOT/app" -I"$SDK_ROOT/app/vl53l9_utils" \
  -I"$SDK_ROOT/lib/media-object/media-c/header-lib/include/public" \
  -I"$SDK_ROOT/lib/media-object/media-c/header-lib/include/public/media-c" \
  -I"$SDK_ROOT/lib/media-object/transform-c/header-lib/include/public" \
  -I"$SDK_ROOT/lib/transform/vl53l9-transform-c/vl53l9-transform-c-algos/include" \
  -I"$SDK_ROOT/lib/transform/vl53l9-transform-c/vl53l9-transform-c-lib/include/public" \
  -I"$SDK_ROOT/lib/transform/vl53l9-transform-c/vl53l9-transform-c-lib/include/private" \
  "$STAB_ROOT/cx3_macos.c" "$STAB_ROOT/vl53l9_macos.c" \
  "$SDK_ROOT/drivers/vl53l9/vl53l9.c" "$SDK_ROOT/app/vl53l9_utils/vl53l9_utils.c" \
  "$SDK_ROOT"/lib/transform/vl53l9-transform-c/vl53l9-transform-c-algos/src/*.c \
  "$SDK_ROOT"/lib/transform/vl53l9-transform-c/vl53l9-transform-c-lib/src/*.c \
  -L/opt/homebrew/opt/libusb/lib -Wl,-rpath,/opt/homebrew/opt/libusb/lib -lusb-1.0 -lm \
  -o "$STAB_ROOT/libvl53l9_macos.dylib"
echo "Built $STAB_ROOT/libvl53l9_macos.dylib"
