// Synchronous APB4 passthrough DUT for stdlib @sequencer + @bfm verification.
module apb4_passthru (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        m_psel,
    input  logic        m_penable,
    input  logic        m_pwrite,
    input  logic [31:0] m_paddr,
    input  logic [31:0] m_pwdata,
    input  logic [3:0]  m_pstrb,
    output logic        m_pready,
    output logic [31:0] m_prdata,
    output logic        m_pslverr,
    output logic        s_psel,
    output logic        s_penable,
    output logic        s_pwrite,
    output logic [31:0] s_paddr,
    output logic [31:0] s_pwdata,
    output logic [3:0]  s_pstrb,
    input  logic        s_pready,
    input  logic [31:0] s_prdata,
    input  logic        s_pslverr
);
    assign s_psel    = m_psel;
    assign s_penable = m_penable;
    assign s_pwrite  = m_pwrite;
    assign s_paddr   = m_paddr;
    assign s_pwdata  = m_pwdata;
    assign s_pstrb   = m_pstrb;
    assign m_pready  = s_pready;
    assign m_prdata  = s_prdata;
    assign m_pslverr = s_pslverr;
endmodule
