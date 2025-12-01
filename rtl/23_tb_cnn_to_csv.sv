module tb_cnn_to_csv;
  import types_pkg::*;
  import model_params_pkg::*;

  logic clk = 0; always #5 clk = ~clk;
  logic rst_n, start, done;
  logic [3:0] pred;
  qint8_t logits[0:DENSE_OUT-1];
  qint8_t img_in[0:IN_H*IN_W*IN_C-1];

  qint8_t tv_images [0:(N_TEST*IN_H*IN_W)-1];
  logic [7:0] tv_labels [0:N_TEST-1];

  cnn_top dut(
    .clk(clk), .rst_n(rst_n), .start(start),
    .img_in(img_in),
    .done(done), .pred(pred), .logits(logits)
  );

  function automatic int img_base(int i); return i*(IN_H*IN_W); endfunction

  integer fd;
  integer i, p, k;

  // watchdog
  longint unsigned cyc;
  localparam longint unsigned MAX_CYCLES = 50_000_000;

  always @(posedge clk) begin
    if (!rst_n) cyc <= 0;
    else begin
      cyc <= cyc + 1;
      if (cyc > MAX_CYCLES) begin
        $display("[WATCHDOG] exceeded MAX_CYCLES=%0d", MAX_CYCLES);
        $fatal(1, "Simulation timeout");
      end
    end
  end

  initial begin
    $readmemh(TV_IMAGES_MEMH, tv_images);
    $readmemh(TV_LABELS_MEMH, tv_labels);

    fd = $fopen("cnn_results.csv", "w");
    if (fd == 0) $fatal(1, "Could not open cnn_results.csv");
    $fwrite(fd, "i,label,pred,log0,log1,log2,log3,log4,log5,log6,log7,log8,log9\n");

    rst_n = 0; start = 0;
    repeat(5) @(posedge clk);
    rst_n = 1;

    for (i = 0; i < N_TEST; i = i + 1) begin
      for (p = 0; p < IN_H*IN_W; p = p + 1)
        img_in[p] = tv_images[img_base(i) + p];

      @(posedge clk); start <= 1;
      @(posedge clk); start <= 0;

      wait(done);
      @(posedge clk);

      $fwrite(fd, "%0d,%0d,%0d", i, tv_labels[i], pred);
      for (k = 0; k < DENSE_OUT; k = k + 1)
        $fwrite(fd, ",%0d", $signed(logits[k]));
      $fwrite(fd, "\n");
    end

    $fclose(fd);
    $display("Wrote cnn_results.csv");
    $finish;
  end
endmodule
