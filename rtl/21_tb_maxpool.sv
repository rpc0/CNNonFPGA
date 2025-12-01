module tb_maxpool;
  import types_pkg::*;
  logic clk=0; always #5 clk=~clk;
  logic rst_n, start, done;

  qint8_t in_mem [0:4*4*1-1];
  qint8_t out_mem[0:2*2*1-1];

  maxpool2x2_int8 #(.H(4),.W(4),.C(1)) dut(
    .clk(clk), .rst_n(rst_n), .start(start),
    .in_mem(in_mem), .out_mem(out_mem), .done(done)
  );

  initial begin
    rst_n=0; start=0;
    repeat(3) @(posedge clk);
    rst_n=1;

    // 4x4:
    //  1  2  3  4
    //  5  6  7  8
    //  9 10 11 12
    // 13 14 15 16
    for (int i=0;i<16;i++) in_mem[i]=qint8_t'(i+1);

    @(posedge clk); start<=1; @(posedge clk); start<=0;
    wait(done); @(posedge clk);

    // pooled:
    // 6  8
    // 14 16
    if (out_mem[0] !== 8'sd6)  $fatal(1);
    if (out_mem[1] !== 8'sd8)  $fatal(1);
    if (out_mem[2] !== 8'sd14) $fatal(1);
    if (out_mem[3] !== 8'sd16) $fatal(1);

    $display("[PASS] maxpool smoke");
    $finish;
  end
endmodule
