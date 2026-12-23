#!/usr/bin/env bash
# Build all solver libraries into build/. Sources are cloned into build/src.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
src=$root/build/src
mkdir -p "$src"
jobs=${JOBS:-4}

clone() {  # url tag dir
    [ -d "$src/$3" ] || git clone --quiet --depth 1 --branch "$2" "$1" "$src/$3"
}

# MoorDyn-C, unmodified and with the contact patch
for variant in orig contbed; do
    dir=moordyn_c_$variant
    clone https://github.com/FloatingArrayDesign/MoorDyn.git v2.7.2 "$dir"
    if [ $variant = contbed ] && ! grep -q "MoorDyn-ContBed" "$src/$dir/source/Line.cpp"; then
        git -C "$src/$dir" apply "$root/patches/moordyn_contbed.patch"
    fi
    b=$src/$dir/build
    cmake -S "$src/$dir" -B "$b" -DCMAKE_BUILD_TYPE=Release -DFORTRAN_WRAPPER=OFF -DPYTHON_WRAPPER=OFF
    cmake --build "$b" -j "$jobs" --target moordyn
    g++ -O3 -shared -fPIC -I"$src/$dir/source" -I"$b" -I"$b/source" "$root/drivers/mdc272_fast_driver.cpp" \
        -L"$b/source" -lmoordyn -Wl,-rpath,"$b/source" -o "$root/build/libmdc272_${variant}_driver.so"
done

# MoorDyn-F
for v in 4.2.1 3.5.3; do
    tag=${v//./}
    dir=openfast_$tag
    clone https://github.com/OpenFAST/openfast.git v$v "$dir"
    b=$src/build_md$tag
    cmake -S "$root/drivers/openfast_moordyn" -B "$b" -DOF_ROOT="$src/$dir"
    cmake --build "$b" -j "$jobs" --target moordyn_c_binding
    gcc -O3 -shared -fPIC "$root/drivers/md${tag}_fast_driver.c" -L"$b/moordyn" -lmoordyn_c_binding \
        -Wl,-rpath,"$b/moordyn" -o "$root/build/libmd${tag}_fast_driver.so"
done

# FEAMooring
of=$src/openfast_353
b=$src/build_md353
grep -q "L-catenary" "$of/modules/feamooring/src/FEAM.f90" || \
    patch -d "$of" -p1 < "$root/patches/feamooring_vertical_line.patch"
mkdir -p "$src/feam"
cd "$src/feam"
gfortran -O3 -finit-local-zero -shared -fPIC -cpp -ffree-line-length-none -fdefault-real-8 -fdefault-double-8 \
    -DOPENFAST_DOUBLE_PRECISION -I"$b/ftnmods" \
    "$of/modules/feamooring/src/FEAMooring_Types.f90" "$of/modules/feamooring/src/FEAM.f90" \
    "$root/drivers/feam_fast_driver.f90" -Wl,--start-group $(find "$b/nwtc-library" -name '*.a') -Wl,--end-group \
    -llapack -lblas -ldl -o "$root/build/libfeam_fast_driver.so"
echo "Libraries written to $root/build"
