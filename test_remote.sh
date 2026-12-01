#!/bin/sh

# TODO(Diego): Use loops
set -e

if [ -z "${BOARD_IP_ADDR}" ]
then
	echo "The environment variable BOARD_IP_ADDR is not set." >&2
	exit 1
fi

(
	cd 3rdparty/strela_pynq
	# This configures the board and runs some simple tests, if something goes
	# wrong in the commands executed on the remote board by ssh this is reported
	# and the error code is returned to the host via ssh.
	make test-board
)

out=build_runtime/models
mkdir -p "$out"
tiny=3rdparty/tiny/benchmark/training

strela_flags="--iree-plugin=estela --iree-strela-pynq-arch-params --iree-llvmcpu-debug-symbols=false --iree-stream-resource-index-bits=32"
cpu_flags="--iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu --iree-llvmcpu-target-triple=armv7a-none-linux-gnueabihf --iree-llvmcpu-target-cpu=generic --iree-llvmcpu-target-cpu-features=+vfp3,+neon --iree-llvmcpu-link-embedded=false --iree-llvmcpu-debug-symbols=false"
host_flags="--iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu --iree-llvmcpu-target-cpu=host"

# The converter prints TOSA in the syntax of its own, older, MLIR; bytecode is
# versioned, so let iree-opt print it in the current one. kws, vww and str_ww
# have their batch pinned to 1 there: they do not compile with it dynamic.
tosa-converter-for-tflite $tiny/anomaly_detection/trained_models/ad01_int8.tflite         -o $out/ad01.mlirbc
tosa-converter-for-tflite $tiny/keyword_spotting/trained_models/kws_ref_model.tflite      -o $out/kws.mlirbc
tosa-converter-for-tflite $tiny/visual_wake_words/trained_models/vww_96_int8.tflite       -o $out/vww.mlirbc
tosa-converter-for-tflite $tiny/streaming_wakeword/trained_models/str_ww_ref_model.tflite -o $out/str_ww.mlirbc
iree-opt                                                    $out/ad01.mlirbc   -o $out/ad01.mlir
iree-opt --iree-plugin=estela --iree-strela-pin-input-batch $out/kws.mlirbc    -o $out/kws.mlir
iree-opt --iree-plugin=estela --iree-strela-pin-input-batch $out/vww.mlirbc    -o $out/vww.mlir
iree-opt --iree-plugin=estela --iree-strela-pin-input-batch $out/str_ww.mlirbc -o $out/str_ww.mlir

# For the board, with STRELA and without, and for this machine's CPU.
iree-compile $strela_flags $out/ad01.mlir   -o $out/ad01_strela.vmfb
iree-compile $strela_flags $out/kws.mlir    -o $out/kws_strela.vmfb
iree-compile $strela_flags $out/vww.mlir    -o $out/vww_strela.vmfb
iree-compile $strela_flags $out/str_ww.mlir -o $out/str_ww_strela.vmfb
iree-compile $cpu_flags    $out/ad01.mlir   -o $out/ad01_cpu.vmfb
iree-compile $cpu_flags    $out/kws.mlir    -o $out/kws_cpu.vmfb
iree-compile $cpu_flags    $out/vww.mlir    -o $out/vww_cpu.vmfb
iree-compile $cpu_flags    $out/str_ww.mlir -o $out/str_ww_cpu.vmfb
iree-compile $host_flags   $out/ad01.mlir   -o $out/ad01_host.vmfb
iree-compile $host_flags   $out/kws.mlir    -o $out/kws_host.vmfb
iree-compile $host_flags   $out/vww.mlir    -o $out/vww_host.vmfb
iree-compile $host_flags   $out/str_ww.mlir -o $out/str_ww_host.vmfb

# Random inputs, and the host's outputs for them. Raw bytes, with their types
# on the command line: an .npy has no signless i8, and --expected_output also
# compares the element type.
head -c $((1*640))       /dev/urandom > $out/ad01_x.bin
head -c $((1*49*10*1))   /dev/urandom > $out/kws_x.bin
head -c $((1*96*96*3))   /dev/urandom > $out/vww_x.bin
head -c $((1*30*1*40))   /dev/urandom > $out/str_ww_x.bin
iree-run-module --device=local-sync --module=$out/ad01_host.vmfb --function=main \
	--input=1x640xi8=@$out/ad01_x.bin --output=@$out/ad01_y.bin > /dev/null
iree-run-module --device=local-sync --module=$out/kws_host.vmfb --function=main \
	--input=1x49x10x1xi8=@$out/kws_x.bin --output=@$out/kws_y.bin > /dev/null
iree-run-module --device=local-sync --module=$out/vww_host.vmfb --function=main \
	--input=1x96x96x3xi8=@$out/vww_x.bin --output=@$out/vww_y.bin > /dev/null
iree-run-module --device=local-sync --module=$out/str_ww_host.vmfb --function=main \
	--input=1x30x1x40xi8=@$out/str_ww_x.bin --output=@$out/str_ww_y.bin > /dev/null

ssh "root@${BOARD_IP_ADDR}" mkdir -p /root/models
scp build_runtime/tools/iree-run-module \
	build_runtime/tools/iree-benchmark-module \
	3rdparty/strela_pynq/build-pynq/lib/libstrela.so \
	$out/*_strela.vmfb \
	$out/*_cpu.vmfb \
	$out/*_x.bin \
	$out/*_y.bin \
	"root@${BOARD_IP_ADDR}:/root/models"

# Quality: the board's outputs must be the host's.
# --device_lead_allocator=1 puts buffers both devices touch in STRELA memory,
# the only memory the CGRA can reach.
ssh "root@${BOARD_IP_ADDR}" << EOF
	set -xe
	cd /root/models
	export LD_LIBRARY_PATH=/root/models
	./iree-run-module --module=ad01_strela.vmfb --function=main \
		--device=local-sync --device=strela --device_lead_allocator=1 \
		--input=1x640xi8=@ad01_x.bin --expected_output=1x640xi8=@ad01_y.bin
	./iree-run-module --module=kws_strela.vmfb --function=main \
		--device=local-sync --device=strela --device_lead_allocator=1 \
		--input=1x49x10x1xi8=@kws_x.bin --expected_output=1x12xi8=@kws_y.bin
	./iree-run-module --module=vww_strela.vmfb --function=main \
		--device=local-sync --device=strela --device_lead_allocator=1 \
		--input=1x96x96x3xi8=@vww_x.bin --expected_output=1x2xi8=@vww_y.bin
	./iree-run-module --module=str_ww_strela.vmfb --function=main \
		--device=local-sync --device=strela --device_lead_allocator=1 \
		--input=1x30x1x40xi8=@str_ww_x.bin --expected_output=1x3xi8=@str_ww_y.bin
	./iree-run-module --module=ad01_cpu.vmfb --function=main --device=local-sync \
		--input=1x640xi8=@ad01_x.bin --expected_output=1x640xi8=@ad01_y.bin
	./iree-run-module --module=kws_cpu.vmfb --function=main --device=local-sync \
		--input=1x49x10x1xi8=@kws_x.bin --expected_output=1x12xi8=@kws_y.bin
	./iree-run-module --module=vww_cpu.vmfb --function=main --device=local-sync \
		--input=1x96x96x3xi8=@vww_x.bin --expected_output=1x2xi8=@vww_y.bin
	./iree-run-module --module=str_ww_cpu.vmfb --function=main --device=local-sync \
		--input=1x30x1x40xi8=@str_ww_x.bin --expected_output=1x3xi8=@str_ww_y.bin
EOF

# Benchmarks: the time per call is the "mean" row of each.
ssh "root@${BOARD_IP_ADDR}" > $out/benchmark.log 2>&1 << EOF || { cat $out/benchmark.log; exit 1; }
	set -xe
	cd /root/models
	export LD_LIBRARY_PATH=/root/models
	./iree-benchmark-module --module=ad01_strela.vmfb --function=main \
		--device=local-sync --device=strela --device_lead_allocator=1 \
		--input=1x640xi8=@ad01_x.bin --benchmark_repetitions=3
	./iree-benchmark-module --module=kws_strela.vmfb --function=main \
		--device=local-sync --device=strela --device_lead_allocator=1 \
		--input=1x49x10x1xi8=@kws_x.bin --benchmark_repetitions=3
	./iree-benchmark-module --module=vww_strela.vmfb --function=main \
		--device=local-sync --device=strela --device_lead_allocator=1 \
		--input=1x96x96x3xi8=@vww_x.bin --benchmark_repetitions=3
	./iree-benchmark-module --module=str_ww_strela.vmfb --function=main \
		--device=local-sync --device=strela --device_lead_allocator=1 \
		--input=1x30x1x40xi8=@str_ww_x.bin --benchmark_repetitions=3
	./iree-benchmark-module --module=ad01_cpu.vmfb --function=main --device=local-sync \
		--input=1x640xi8=@ad01_x.bin --benchmark_repetitions=3
	./iree-benchmark-module --module=kws_cpu.vmfb --function=main --device=local-sync \
		--input=1x49x10x1xi8=@kws_x.bin --benchmark_repetitions=3
	./iree-benchmark-module --module=vww_cpu.vmfb --function=main --device=local-sync \
		--input=1x96x96x3xi8=@vww_x.bin --benchmark_repetitions=3
	./iree-benchmark-module --module=str_ww_cpu.vmfb --function=main --device=local-sync \
		--input=1x30x1x40xi8=@str_ww_x.bin --benchmark_repetitions=3
EOF
cat $out/benchmark.log
