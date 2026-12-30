#!/bin/bash
set -euo pipefail

# GGML reads a separate UTF-8 byte range for each shader at device initialization.
cd "$(dirname "$1")"
echo '.section __DATA,__ggml_metallib'
for kernel in *.metal; do
    case "$kernel" in
        *_common.metal) continue ;;
    esac
    symbol="_ggml_metallib_$(basename "$kernel" .metal)"
    echo ".globl ${symbol}_start, ${symbol}_end"
    echo "${symbol}_start:"
    sed -e '/^#include "common.h"/r common.h' \
        -e '/^#include "dequantize.h"/r dequantize.h' \
        -e '/^#include "quantize.h"/r quantize.h' \
        -e '/^#include "fa_common.metal"/r fa_common.metal' \
        -e '/^#include "fa_vec_common.metal"/r fa_vec_common.metal' \
        -e '/^#include "/d' "$kernel" |
        sed -e '/^#include "common.h"/d' -e '/^#pragma once/d' \
            -e '/^#include "ggml-metal-impl.h"/r ../ggml-metal-impl.h' \
            -e '/^#include "ggml-metal-impl.h"/d' \
            -e '/__embed_ggml-common.h__/r ../../ggml-common.h' \
            -e '/__embed_ggml-common.h__/d' |
        sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/^/.ascii "/' -e 's/$/\\n"/'
    echo "${symbol}_end:"
done
