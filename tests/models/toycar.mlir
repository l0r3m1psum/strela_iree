// RUN: tosa-converter-for-tflite %S/../../3rdparty/tiny/benchmark/training/anomaly_detection/trained_models/ToyCar/baseline_tf23/model/model_ToyCar_quant_fullint_micro_intio.tflite -o %t.mlirbc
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

// The anomaly detection baseline that ad01 was trained from, with the same
// ten layers: the same checks as ad01.mlir.

// STRELA:          format = "strela_bitstream"
// STRELA-NOT:      format = "strela_bitstream"
// STRELA-COUNT-10: hal.command_buffer.dispatch<{{.+}}> target(%__strela0_
// STRELA-NOT:      hal.command_buffer.dispatch<{{.+}}> target(%__strela0_

// CPU-COUNT-11: hal.command_buffer.dispatch<{{.+}}> target(%__cpu0_
// CPU-NOT:      hal.command_buffer.dispatch<{{.+}}> target(%__cpu0_

// WEIGHTS:       util.initializer
// WEIGHTS:       hal.device.queue.read<%strela0
// WEIGHTS-LABEL: util.func public @main
// WEIGHTS-NOT:   hal.device.queue.read

// COPIES: util.func public @main
