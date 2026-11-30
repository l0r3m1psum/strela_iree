// RUN: tosa-converter-for-tflite %S/../../3rdparty/tiny/benchmark/training/visual_wake_words/trained_models/vww_96_int8.tflite -o %t.mlirbc
// RUN: iree-compile --iree-plugin=estela --iree-strela-pynq-arch-params \
// RUN:   --iree-llvmcpu-debug-symbols=false --iree-stream-resource-index-bits=32 \
// RUN:   --iree-strela-pin-batch-to-one --compile-to=hal %t.mlirbc -o %t.mlir
// RUN: FileCheck %s --check-prefix=STRELA < %t.mlir
// RUN: FileCheck %s --check-prefix=WEIGHTS < %t.mlir
// RUN: FileCheck %s --check-prefix=COPIES \
// RUN:   --implicit-check-not=copy_buffer --implicit-check-not=update_buffer \
// RUN:   --implicit-check-not=fill_buffer --implicit-check-not=queue.copy \
// RUN:   --implicit-check-not=queue.fill --implicit-check-not=_memcpy < %t.mlir

// MLPerf Tiny visual wake words (MobileNet). STRELA runs its thirteen 1x1
// convolutions, the rest stays on the CPU. The batch is pinned to 1 as in
// kws.mlir.

// STRELA:          format = "strela_bitstream"
// STRELA-NOT:      format = "strela_bitstream"
// STRELA-COUNT-13: hal.command_buffer.dispatch<{{.+}}> target(%__strela0_
// STRELA-NOT:      hal.command_buffer.dispatch<{{.+}}> target(%__strela0_

// WEIGHTS:       util.initializer
// WEIGHTS:       hal.device.queue.read<%strela0
// WEIGHTS-LABEL: util.func public @main
// WEIGHTS-NOT:   hal.device.queue.read

// No copies. The fills and the copy are the CPU's padding of the
// convolutions, as in kws.mlir: plain IREE has exactly these.
// COPIES:          hal.command_buffer.fill_buffer
// COPIES:          @main_dispatch_0_slow_memcpy)
// COPIES-COUNT-13: hal.command_buffer.fill_buffer
// COPIES:          util.func public @main
