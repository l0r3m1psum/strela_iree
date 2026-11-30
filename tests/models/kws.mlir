// RUN: tosa-converter-for-tflite %S/../../3rdparty/tiny/benchmark/training/keyword_spotting/trained_models/kws_ref_model.tflite -o %t.mlirbc
// RUN: iree-compile --iree-plugin=estela --iree-strela-pynq-arch-params \
// RUN:   --iree-llvmcpu-debug-symbols=false --iree-stream-resource-index-bits=32 \
// RUN:   --iree-strela-pin-batch-to-one --compile-to=hal %t.mlirbc -o %t.mlir
// RUN: FileCheck %s --check-prefix=STRELA < %t.mlir
// RUN: FileCheck %s --check-prefix=WEIGHTS < %t.mlir
// RUN: FileCheck %s --check-prefix=COPIES \
// RUN:   --implicit-check-not=copy_buffer --implicit-check-not=update_buffer \
// RUN:   --implicit-check-not=fill_buffer --implicit-check-not=queue.copy \
// RUN:   --implicit-check-not=queue.fill --implicit-check-not=_memcpy < %t.mlir

// MLPerf Tiny keyword spotting (DS-CNN). STRELA runs its four 1x1
// convolutions, the rest stays on the CPU.
//
// The batch is pinned to 1 (--iree-strela-pin-batch-to-one): with it dynamic, llvm-cpu rejects some
// of the CPU dispatches. A memref.alloca sized by the batch reaches
// LLVMCPUCheckIRBeforeLLVMConversion, which can't bound an unbounded
// dimension and finds "216172782113783808 bytes" against its 32 KB stack
// limit. Not a STRELA limitation: plain IREE rejects them the same way.
// vww.mlir and str_ww.mlir pin it for the same reason.

// STRELA:         format = "strela_bitstream"
// STRELA-NOT:     format = "strela_bitstream"
// STRELA-COUNT-4: hal.command_buffer.dispatch<{{.+}}> target(%__strela0_
// STRELA-NOT:     hal.command_buffer.dispatch<{{.+}}> target(%__strela0_

// WEIGHTS:       util.initializer
// WEIGHTS:       hal.device.queue.read<%strela0
// WEIGHTS-LABEL: util.func public @main
// WEIGHTS-NOT:   hal.device.queue.read

// No copies. The fills and the copy below are the CPU's padding of the
// convolutions (the copy puts the model's input inside the padding of the
// first one): plain IREE, without the plugin, has exactly these.
// COPIES:         hal.command_buffer.fill_buffer
// COPIES:         @main_dispatch_0_slow_memcpy)
// COPIES-COUNT-4: hal.command_buffer.fill_buffer
// COPIES:         util.func public @main
