// RUN: tosa-converter-for-tflite %S/../../3rdparty/tiny/benchmark/training/streaming_wakeword/trained_models/str_ww_ref_model.tflite -o %t.mlirbc
// RUN: iree-compile --iree-plugin=estela --iree-strela-pynq-arch-params \
// RUN:   --iree-llvmcpu-debug-symbols=false --iree-stream-resource-index-bits=32 \
// RUN:   --iree-strela-pin-batch-to-one --compile-to=hal %t.mlirbc -o %t.mlir
// RUN: FileCheck %s --check-prefix=STRELA < %t.mlir
// RUN: FileCheck %s --check-prefix=WEIGHTS < %t.mlir
// RUN: FileCheck %s --check-prefix=COPIES \
// RUN:   --implicit-check-not=copy_buffer --implicit-check-not=update_buffer \
// RUN:   --implicit-check-not=fill_buffer --implicit-check-not=queue.copy \
// RUN:   --implicit-check-not=queue.fill --implicit-check-not=_memcpy < %t.mlir

// MLPerf Tiny streaming wakeword. STRELA runs its three 1x1 convolutions, the
// rest stays on the CPU. The batch is pinned to 1 as in kws.mlir.

// STRELA:         format = "strela_bitstream"
// STRELA-NOT:     format = "strela_bitstream"
// STRELA-COUNT-3: hal.command_buffer.dispatch<{{.+}}> target(%__strela0_
// STRELA-NOT:     hal.command_buffer.dispatch<{{.+}}> target(%__strela0_

// WEIGHTS:       util.initializer
// WEIGHTS:       hal.device.queue.read<%strela0
// WEIGHTS-LABEL: util.func public @main
// WEIGHTS-NOT:   hal.device.queue.read

// COPIES: util.func public @main
