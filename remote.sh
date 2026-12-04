#!/bin/sh

set -e

if [ -z "${BOARD_IP_ADDR}" ]
then
	echo "The environment variable BOARD_IP_ADDR is not set." >&2
	exit 1
fi

if [ "$1" != test -a "$1" != benchmark -a "$1" != trace -a "$1" != perf ]
then
	echo "Usage: $0 [test|benchmark|trace|perf]"
	exit 2
fi

out=build_runtime/models
tiny=3rdparty/tiny/benchmark/training

strela_flags="--iree-plugin=estela --iree-strela-pynq-arch-params --iree-llvmcpu-debug-symbols=false --iree-stream-resource-index-bits=32"
cpu_flags="--iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu --iree-llvmcpu-target-triple=armv7a-none-linux-gnueabihf --iree-llvmcpu-target-cpu=generic --iree-llvmcpu-target-cpu-features=+vfp3,+neon --iree-llvmcpu-link-embedded=false --iree-llvmcpu-debug-symbols=false"
host_flags="--iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu --iree-llvmcpu-target-cpu=host"

models="
ad01    anomaly_detection/trained_models/ad01_int8.tflite          1x640xi8      1x640xi8
kws     keyword_spotting/trained_models/kws_ref_model.tflite       1x49x10x1xi8  1x12xi8
vww     visual_wake_words/trained_models/vww_96_int8.tflite        1x96x96x3xi8  1x2xi8
str_ww  streaming_wakeword/trained_models/str_ww_ref_model.tflite  1x30x1x40xi8  1x3xi8
"

# Setup Board ##################################################################

(
	cd 3rdparty/strela_pynq
	# This configures the board and runs some simple tests, if something goes
	# wrong in the commands executed on the remote board by ssh this is reported
	# and the error code is returned to the host via ssh.
	make test-board
) &
pids=$!

rm -rf "$out"
mkdir -p "$out"

ssh "root@${BOARD_IP_ADDR}" rm -rf /root/models
ssh "root@${BOARD_IP_ADDR}" mkdir -p /root/models
scp build_runtime/tools/iree-run-module \
	build_runtime/tools/iree-benchmark-module \
	3rdparty/strela_pynq/build-pynq/lib/libstrela.so \
	"root@${BOARD_IP_ADDR}:/root/models" &
pids="$pids $!"

while read -r name path input output
do
	[ -n "$name" ] || continue  # the first and last blank lines
	pin="--iree-plugin=estela --iree-strela-pin-input-batch"
	if [ "$name" = ad01 ]
	then
		pin=""
	fi

	(
		# The converter prints TOSA in the syntax of its own, older, MLIR;
		# bytecode is versioned, so let iree-opt print it in the current one.
		tosa-converter-for-tflite "$tiny/$path" -o "${out}/${name}.mlirbc"
		iree-opt $pin "${out}/${name}.mlirbc" -o "${out}/${name}.mlir"

		iree-compile $strela_flags "${out}/${name}.mlir" -o "${out}/${name}_strela.vmfb"
		iree-compile $cpu_flags    "${out}/${name}.mlir" -o "${out}/${name}_cpu.vmfb"
		iree-compile $host_flags   "${out}/${name}.mlir" -o "${out}/${name}_host.vmfb"

		head -c $(( $(echo "${input%x*}" | tr x '*') )) /dev/urandom > "$out/${name}_x.bin"
		iree-run-module --device=local-sync \
			--module="$out/${name}_host.vmfb" --function=main \
			--input="$input=@$out/${name}_x.bin" --output="@$out/${name}_y.bin"

		scp "${out}/${name}_strela.vmfb" "${out}/${name}_cpu.vmfb" \
			"${out}/${name}_x.bin" "${out}/${name}_y.bin" \
			"root@${BOARD_IP_ADDR}:/root/models"
	) &
	pids="$pids $!"
# We can't echo(1) in the while because otherwise the loop runs in a sub-shell
# and it updates a fresh pids variable.
done <<EOF
$models
EOF

for pid in $pids
do
  wait "$pid"
done

###############################################################################

if [ "$1" = test ]
then
	ssh "root@${BOARD_IP_ADDR}" <<-EOF
		set -xe
		cd /root/models
		export LD_LIBRARY_PATH=/root/models

		# TODO(Diego): all the STRELA tests could run in the background to also test
		# multiprocess STRELA driver, but first we need to allocate less memory (or
		# even better allocate it dynamically) when opening a STRELA device.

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

		./iree-run-module --module=ad01_cpu.vmfb --function=main \
			--device=local-sync \
			--input=1x640xi8=@ad01_x.bin --expected_output=1x640xi8=@ad01_y.bin
		./iree-run-module --module=kws_cpu.vmfb --function=main \
			--device=local-sync \
			--input=1x49x10x1xi8=@kws_x.bin --expected_output=1x12xi8=@kws_y.bin
		./iree-run-module --module=vww_cpu.vmfb --function=main \
			--device=local-sync \
			--input=1x96x96x3xi8=@vww_x.bin --expected_output=1x2xi8=@vww_y.bin
		./iree-run-module --module=str_ww_cpu.vmfb --function=main \
			--device=local-sync \
			--input=1x30x1x40xi8=@str_ww_x.bin --expected_output=1x3xi8=@str_ww_y.bin
	EOF
fi

if [ "$1" = benchmark ]
then
	ssh "root@${BOARD_IP_ADDR}" > $out/benchmark.log 2>&1 <<-EOF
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

		./iree-benchmark-module --module=ad01_cpu.vmfb --function=main \
			--device=local-sync \
			--input=1x640xi8=@ad01_x.bin --benchmark_repetitions=3
		./iree-benchmark-module --module=kws_cpu.vmfb --function=main \
			--device=local-sync \
			--input=1x49x10x1xi8=@kws_x.bin --benchmark_repetitions=3
		./iree-benchmark-module --module=vww_cpu.vmfb --function=main \
			--device=local-sync \
			--input=1x96x96x3xi8=@vww_x.bin --benchmark_repetitions=3
		./iree-benchmark-module --module=str_ww_cpu.vmfb --function=main \
			--device=local-sync \
			--input=1x30x1x40xi8=@str_ww_x.bin --benchmark_repetitions=3
	EOF
	# Wall time per call of each module: the mean and stddev of the repetitions,
	# under the module named by the xtrace line before them.
	awk '
	/^\+ .*iree-benchmark-module/ {
		for (i = 1; i <= NF; i++)
			if ($i ~ /^--module=/) {
				module = substr($i, 10)
				sub(/\.vmfb$/, "", module)
			}
	}
	/^BM_.*_mean / { mean = $2 " " $3 }
	/^BM_.*_stddev / { stddev = $2 " " $3 }
	# The last row of the table, just used as a hook for reporting.
	/^BM_.*_cv / {
		printf "%-16s %10s +- %s\n", module, mean, stddev
	}
	' $out/benchmark.log
fi

if [ "$1" = trace ]
then
	ssh "root@${BOARD_IP_ADDR}" <<-EOF
		set -xe
		cd /root/models

		# strela_job_submit  ioctl(STRELA_SUBMIT)
		# strela_job_wait    poll, ioctl(SYNC_IOC_FILE_INFO)
		# strela_job_free    close

		strace -f -c -e trace=ioctl,poll,close \
			./iree-run-module \
				--module=ad01_strela.vmfb --function=main \
				--device=local-sync --device=strela --device_lead_allocator=1 \
				--input=1x640xi8=@ad01_x.bin > /dev/null

		strace -f -X verbose -e trace=ioctl,poll,close -o /tmp/sc.log \
			./iree-run-module \
				--module=ad01_strela.vmfb --function=main \
				--device=local-sync --device=strela --device_lead_allocator=1 \
				--input=1x640xi8=@ad01_x.bin > /dev/null \
		&& sed "
			s|\(0xc0[0-9a-f][0-9a-f]6440\) /\* [^*]* \*/|\1 /* STRELA_GEM_NEW */|;
			s|\(0x40[0-9a-f][0-9a-f]6441\) /\* [^*]* \*/|\1 /* STRELA_GEM_SYNC */|;
			s|\(0xc0[0-9a-f][0-9a-f]6442\) /\* [^*]* \*/|\1 /* STRELA_SUBMIT */|" /tmp/sc.log
	EOF
fi

if [ "$1" = perf ]
then
	# -k mono: put perf's timestamps on the same clock as the ns field (CLOCK_MONOTONIC)
	ssh "root@${BOARD_IP_ADDR}" <<-'EOF'
		set -e
		cd /root/models
		export LD_LIBRARY_PATH=/root/models

		perf record -q -a -k mono -e strela:strela_job_done -o /tmp/strela.data -- \
			./iree-run-module --module=ad01_strela.vmfb --function=main \
			--device=local-sync --device=strela --device_lead_allocator=1 \
			--input=1x640xi8=@ad01_x.bin > /dev/null
		perf script -i /tmp/strela.data
	EOF
fi
