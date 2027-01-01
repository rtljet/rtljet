// 64-bit streaming CRC engine with valid/ready backpressure.
module crc64_stream (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    output logic        in_ready,
    input  logic [63:0] in_data,
    input  logic        in_last,
    output logic        out_valid,
    input  logic        out_ready,
    output logic [63:0] out_crc
);
    localparam logic [63:0] POLY = 64'h9E37_79B9_7F4A_7C15;

    logic [63:0] acc;
    logic [63:0] nxt;

    assign in_ready = !out_valid || out_ready;
    assign nxt      = {acc[62:0], acc[63]} ^ in_data ^ POLY;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            acc       <= 64'd0;
            out_valid <= 1'b0;
            out_crc   <= 64'd0;
        end else begin
            if (out_valid && out_ready) begin
                out_valid <= 1'b0;
            end
            if (in_valid && in_ready) begin
                if (in_last) begin
                    acc       <= 64'd0;
                    out_valid <= 1'b1;
                    out_crc   <= nxt;
                end else begin
                    acc <= nxt;
                end
            end
        end
    end
endmodule
