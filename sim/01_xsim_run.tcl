# sim/01_xsim_run.tcl
# Run from repo root:
#   vivado -mode batch -source sim/01_xsim_run.tcl -tclargs tb_cnn_smoke
# or
#   vivado -mode batch -source sim/01_xsim_run.tcl -tclargs tb_cnn_to_csv

proc die {msg} {
  puts stderr $msg
  exit 1
}

set tb "tb_cnn_smoke"
if {[llength $argv] >= 1} {
  set tb [lindex $argv 0]
}

set repo_root [file normalize [pwd]]
set sim_dir   [file join $repo_root sim]
set out_dir   [file join $sim_dir xsim_out]

file mkdir $out_dir

puts "Repo root: $repo_root"
puts "TB:        $tb"
puts "Out dir:   $out_dir"

# Compile order matters: generated params pkg first, then other pkgs, then modules, then TBs
set srcs [list \
  "rtl/generated/13_model_params_pkg.sv" \
  "rtl/01_types_pkg.sv" \
  "rtl/02_quant_math_pkg.sv" \
  "rtl/03_relu_int8.sv" \
  "rtl/04_maxpool2x2_int8.sv" \
  "rtl/05_conv2d_int8_core.sv" \
  "rtl/06_conv0.sv" \
  "rtl/07_pool0.sv" \
  "rtl/08_conv1.sv" \
  "rtl/09_pool1.sv" \
  "rtl/10_dense_int8_core.sv" \
  "rtl/11_dense0.sv" \
  "rtl/12_cnn_top.sv" \
  "rtl/20_tb_relu.sv" \
  "rtl/21_tb_maxpool.sv" \
  "rtl/22_tb_cnn_smoke.sv" \
  "rtl/23_tb_cnn_to_csv.sv" \
  "rtl/24_tb_dense_pred.sv"\
]

# Verify files exist
foreach f $srcs {
  set p [file join $repo_root $f]
  if {![file exists $p]} { die "Missing RTL source: $p" }
}

# Clean previous run artifacts
foreach f [glob -nocomplain -directory $out_dir *] {
  file delete -force $f
}

# Compile
set xvlog_cmd [list xvlog -sv -nolog -work work]
foreach f $srcs {
  lappend xvlog_cmd [file join $repo_root $f]
}
puts "\n==> xvlog\n$xvlog_cmd"
if {[catch {eval exec $xvlog_cmd} res]} { die "xvlog failed:\n$res" }

# Elaborate
set xelab_cmd [list xelab -nolog -debug typical -timescale 1ns/1ps -L work $tb -s ${tb}_sim]
puts "\n==> xelab\n$xelab_cmd"
if {[catch {eval exec $xelab_cmd} res]} { die "xelab failed:\n$res" }

# Run
# Run from repo root so $readmemh paths in model_params_pkg resolve correctly.
set xsim_cmd [list xsim ${tb}_sim -nolog -tclbatch [file join $sim_dir 00_xsim_do.tcl]]
puts "\n==> xsim\n$xsim_cmd"
if {[catch {eval exec $xsim_cmd} res]} { die "xsim failed:\n$res" }

puts "\nDONE. If you ran tb_cnn_to_csv, check: $repo_root/cnn_results.csv"
exit 0
