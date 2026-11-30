// RUN: tosa-converter-for-tflite %S/../../3rdparty/tiny/benchmark/training/anomaly_detection/trained_models/ad01_int8.tflite -o %t.mlirbc
// RUN: iree-compile --iree-plugin=estela --iree-strela-pynq-arch-params \
// RUN:   --iree-llvmcpu-debug-symbols=false --iree-stream-resource-index-bits=32 \
// RUN:   --compile-to=hal %t.mlirbc -o %t.mlir
// RUN: FileCheck %s --check-prefix=STRELA < %t.mlir
// RUN: FileCheck %s --check-prefix=CPU < %t.mlir
// RUN: FileCheck %s --check-prefix=WEIGHTS < %t.mlir
// RUN: FileCheck %s --check-prefix=COPIES \
// RUN:   --implicit-check-not=copy_buffer --implicit-check-not=update_buffer \
// RUN:   --implicit-check-not=fill_buffer --implicit-check-not=queue.copy \
// RUN:   --implicit-check-not=queue.fill --implicit-check-not=_memcpy < %t.mlir

// MLPerf Tiny anomaly detection: ten fully connected layers, with the batch
// left dynamic as the converter writes it.
//
// Each model test compiles a model as tests/board builds it for STRELA, up
// to the HAL, and checks what PLAN.md says can be seen in the compiled
// program without running it: which contractions run on STRELA, that
// nothing is copied, and that the weights are uploaded once. The .tflite
// files are converted by tosa-converter-for-tflite, which setup_env.sh puts
// on the PATH. The --implicit-check-not flags reject every copy and fill;
// the ones a test expects it matches, and FileCheck then exempts them.

// All ten layers run on STRELA, from one linked executable.
// STRELA:          format = "strela_bitstream"
// STRELA-NOT:      format = "strela_bitstream"
// STRELA-COUNT-10: hal.command_buffer.dispatch<{{.+}}> target(%__strela0_
// STRELA-NOT:      hal.command_buffer.dispatch<{{.+}}> target(%__strela0_

// Each layer is two dispatches: the contraction on STRELA, and one on the CPU
// for the bias, the zero point correction, the rescale, the clamp and the
// widening of the next layer's input. Plus the widening of the model's input:
// 11 on the CPU.
// CPU-COUNT-11: hal.command_buffer.dispatch<{{.+}}> target(%__cpu0_
// CPU-NOT:      hal.command_buffer.dispatch<{{.+}}> target(%__cpu0_

// The weights are read into STRELA's memory once, when the module loads, and
// an inference never reads them again.
// WEIGHTS:       util.initializer
// WEIGHTS:       hal.device.queue.read<%strela0
// WEIGHTS-LABEL: util.func public @main
// WEIGHTS-NOT:   hal.device.queue.read

// Zero copy: STRELA reads what the CPU wrote, and the CPU what STRELA wrote, in
// place.
// COPIES: util.func public @main
