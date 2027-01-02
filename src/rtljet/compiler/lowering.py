"""Shared word-level LLVM IR lowering helpers reused by word and warp-kway backends."""

from __future__ import annotations

from typing import Callable

from rtljet.frontend.netlist import CellInfo, parse_param_int

SUPPORTED_WORD_COMB_TYPES = frozenset({
    "$lut", "$pos", "$neg", "$add", "$sub", "$mul", "$and", "$or", "$xor", "$xnor",
    "$shl", "$sshl", "$shr", "$sshr", "$shift", "$shiftx",
    "$eq", "$ne", "$eqx", "$nex", "$lt", "$le", "$gt", "$ge",
    "$logic_and", "$logic_or", "$logic_not",
    "$reduce_or", "$reduce_bool", "$reduce_and", "$reduce_xor", "$reduce_xnor",
    "$not", "$mux", "$pmux", "$slice", "$concat",
})


def dff_ctrl_key(cell: CellInfo, *, include_clock: bool = False) -> str:
    """Return a canonical grouping key for a word-level DFF's control pins and polarities."""
    en = (
        ",".join(str(b) for b in cell.connections["EN"])
        + ":"
        + str(parse_param_int(cell.parameters.get("EN_POLARITY", 1)))
        if "EN" in cell.connections
        else "none"
    )
    if "SRST" in cell.connections:
        rst = (
            "S:"
            + ",".join(str(b) for b in cell.connections["SRST"])
            + ":"
            + str(parse_param_int(cell.parameters.get("SRST_POLARITY", 1)))
        )
    elif "ARST" in cell.connections:
        rst = (
            "A:"
            + ",".join(str(b) for b in cell.connections["ARST"])
            + ":"
            + str(parse_param_int(cell.parameters.get("ARST_POLARITY", 1)))
        )
    else:
        rst = "none"
    if include_clock:
        ck_bits = cell.connections.get("CLK") or cell.connections.get("C") or []
        ck = ",".join(str(b) for b in ck_bits)
        return f"{cell.cell_type}|{en}|{rst}|CLK:{ck}"
    return f"{cell.cell_type}|{en}|{rst}"


class WordIRBuilder:
    """Stateful helper emitting bit assembly, resize, polarity, and combinational cell LLVM IR."""

    def __init__(
        self,
        *,
        module_name: str,
        lines: list[str],
        next_ssa: Callable[[str], str],
        bit_source: dict[int, tuple[str, int, int]] | None = None,
    ) -> None:
        self.module_name = module_name
        self.lines = lines
        self.next_ssa = next_ssa
        self.bit_source: dict[int, tuple[str, int, int]] = bit_source if bit_source is not None else {}

    def bind_bits(self, bits: list[int | str], var_name: str, width: int) -> None:
        for i, b in enumerate(bits):
            if isinstance(b, int):
                self.bit_source[b] = (var_name, i, width)

    def assemble_bits(self, bits: list[int | str]) -> tuple[str, int]:
        lines = self.lines
        bit_source = self.bit_source
        next_ssa = self.next_ssa
        w = len(bits)
        if w == 0:
            return ("0", 1)
        if all(not isinstance(b, int) for b in bits):
            val = 0
            for i, b in enumerate(bits):
                if b == "1":
                    val |= 1 << i
            return (str(val), w)

        # Fast path: contiguous slice of a single SSA value
        if isinstance(bits[0], int) and bits[0] in bit_source:
            v0, off0, w0 = bit_source[bits[0]]
            contiguous = True
            for i in range(1, w):
                b = bits[i]
                if not isinstance(b, int) or b not in bit_source:
                    contiguous = False
                    break
                vi, offi, _ = bit_source[b]
                if vi != v0 or offi != off0 + i:
                    contiguous = False
                    break
            if contiguous:
                if off0 == 0 and w0 == w:
                    return (v0, w)
                cur = v0
                if off0 > 0:
                    sh = next_ssa("sh")
                    lines.append(f"  {sh} = lshr i{w0} {cur}, {off0}")
                    cur = sh
                if w0 > w:
                    tr = next_ssa("tr")
                    lines.append(f"  {tr} = trunc i{w0} {cur} to i{w}")
                    return (tr, w)
                if w0 < w:
                    ze = next_ssa("ze")
                    lines.append(f"  {ze} = zext i{w0} {cur} to i{w}")
                    return (ze, w)
                return (cur, w)

        acc = "0"
        i = 0
        while i < w:
            b = bits[i]
            if not isinstance(b, int):
                if b != "1":
                    i += 1
                    continue
                j = i
                mask = 0
                while j < w and bits[j] == "1":
                    mask |= 1 << j
                    j += 1
                n = next_ssa("c")
                lines.append(f"  {n} = or i{w} {acc}, {mask}")
                acc = n
                i = j
                continue
            src = bit_source.get(b)
            if src is None:
                raise ValueError(f"Undriven net bit {b} in '{self.module_name}'")
            s_var, s_off, s_w = src
            run = 1
            while i + run < w:
                bn = bits[i + run]
                if not isinstance(bn, int):
                    break
                sn = bit_source.get(bn)
                if sn is None or sn[0] != s_var or sn[1] != s_off + run:
                    break
                run += 1
            sl = s_var
            if s_off > 0:
                sh = next_ssa("sh")
                lines.append(f"  {sh} = lshr i{s_w} {sl}, {s_off}")
                sl = sh
            if s_w > run:
                tr = next_ssa("tr")
                lines.append(f"  {tr} = trunc i{s_w} {sl} to i{run}")
                sl = tr
            ext = sl
            if run < w:
                ze = next_ssa("ze")
                lines.append(f"  {ze} = zext i{run} {sl} to i{w}")
                ext = ze
            if i > 0:
                shl = next_ssa("sl")
                lines.append(f"  {shl} = shl i{w} {ext}, {i}")
                ext = shl
            o = next_ssa("or")
            lines.append(f"  {o} = or i{w} {acc}, {ext}")
            acc = o
            i += run
        return (acc, w)

    def resize_val(self, val: tuple[str, int], target_w: int, signed: bool = False) -> str:
        var, w = val
        if w == target_w:
            return var
        r = self.next_ssa("rs")
        if w < target_w:
            op = "sext" if signed else "zext"
            self.lines.append(f"  {r} = {op} i{w} {var} to i{target_w}")
        else:
            self.lines.append(f"  {r} = trunc i{w} {var} to i{target_w}")
        return r

    def mk_pol(self, sig_var: str, pol: int) -> str:
        if pol == 1:
            return sig_var
        n = self.next_ssa("pol")
        self.lines.append(f"  {n} = xor i1 {sig_var}, 1")
        return n

    def emit_comb_cell(self, cell: CellInfo, *, backend_label: str) -> None:
        lines = self.lines
        next_ssa = self.next_ssa
        assemble_bits = self.assemble_bits
        resize_val = self.resize_val
        t = cell.cell_type
        y_bits = cell.connections["Y"]
        y_w = len(y_bits)
        y_var = next_ssa("c")

        if t == "$lut":
            a_bits = cell.connections["A"]
            lut_w = len(a_bits)
            lut_val = parse_param_int(cell.parameters.get("LUT", 0))
            if lut_w == 1:
                a0 = assemble_bits([a_bits[0]])[0]
                if lut_val == 0:
                    lines.append(f"  {y_var} = or i1 0, 0")
                elif lut_val == 1:
                    lines.append(f"  {y_var} = xor i1 {a0}, 1")
                elif lut_val == 2:
                    lines.append(f"  {y_var} = or i1 {a0}, 0")
                else:
                    lines.append(f"  {y_var} = or i1 1, 0")
            else:
                if lut_w > 5:
                    raise ValueError(f"Unsupported $lut width {lut_w} > 5 in {backend_label} mode ({cell.name})")
                idx32 = resize_val(assemble_bits(a_bits), 32, False)
                sh = next_ssa("lsh")
                lines.append(f"  {sh} = lshr i32 {lut_val}, {idx32}")
                lines.append(f"  {y_var} = trunc i32 {sh} to i1")
        elif t == "$pos":
            a_s = parse_param_int(cell.parameters.get("A_SIGNED", 0)) != 0
            a_r = resize_val(assemble_bits(cell.connections["A"]), y_w, a_s)
            lines.append(f"  {y_var} = or i{y_w} {a_r}, 0")
        elif t == "$neg":
            a_s = parse_param_int(cell.parameters.get("A_SIGNED", 0)) != 0
            a_r = resize_val(assemble_bits(cell.connections["A"]), y_w, a_s)
            lines.append(f"  {y_var} = sub i{y_w} 0, {a_r}")
        elif t in ("$add", "$sub", "$mul", "$and", "$or", "$xor"):
            a_s = parse_param_int(cell.parameters.get("A_SIGNED", 0)) != 0
            b_s = parse_param_int(cell.parameters.get("B_SIGNED", 0)) != 0
            a_r = resize_val(assemble_bits(cell.connections["A"]), y_w, a_s)
            b_r = resize_val(assemble_bits(cell.connections["B"]), y_w, b_s)
            lines.append(f"  {y_var} = {t[1:]} i{y_w} {a_r}, {b_r}")
        elif t == "$xnor":
            a_s = parse_param_int(cell.parameters.get("A_SIGNED", 0)) != 0
            b_s = parse_param_int(cell.parameters.get("B_SIGNED", 0)) != 0
            a_r = resize_val(assemble_bits(cell.connections["A"]), y_w, a_s)
            b_r = resize_val(assemble_bits(cell.connections["B"]), y_w, b_s)
            xv = next_ssa("xn")
            lines.append(f"  {xv} = xor i{y_w} {a_r}, {b_r}")
            lines.append(f"  {y_var} = xor i{y_w} {xv}, -1")
        elif t in ("$shl", "$sshl", "$shr", "$sshr", "$shift", "$shiftx"):
            a_s = parse_param_int(cell.parameters.get("A_SIGNED", 0)) != 0
            b_s = parse_param_int(cell.parameters.get("B_SIGNED", 0)) != 0
            a_val = assemble_bits(cell.connections["A"])
            b_val = assemble_bits(cell.connections["B"])
            op_w = max(y_w, a_val[1])
            cmp_w = max(op_w, b_val[1], 32)
            a_r = resize_val(a_val, op_w, a_s)
            if t in ("$shift", "$shiftx") and b_s:
                b_ext = resize_val(b_val, cmp_w, True)
                is_neg = next_ssa("sneg")
                b_neg = next_ssa("sbn")
                mag = next_ssa("smag")
                cmp = next_ssa("sc")
                lines.append(f"  {is_neg} = icmp slt i{cmp_w} {b_ext}, 0")
                lines.append(f"  {b_neg} = sub i{cmp_w} 0, {b_ext}")
                lines.append(f"  {mag} = select i1 {is_neg}, i{cmp_w} {b_neg}, i{cmp_w} {b_ext}")
                lines.append(f"  {cmp} = icmp uge i{cmp_w} {mag}, {op_w}")
                sh_amt = resize_val((mag, cmp_w), op_w, False)
                sh_safe = next_ssa("ssafe")
                sh_l = next_ssa("shl")
                sh_r = next_ssa("shr")
                sh_dir = next_ssa("sdir")
                res = next_ssa("sr")
                lines.append(f"  {sh_safe} = select i1 {cmp}, i{op_w} 0, i{op_w} {sh_amt}")
                lines.append(f"  {sh_l} = shl i{op_w} {a_r}, {sh_safe}")
                lines.append(f"  {sh_r} = lshr i{op_w} {a_r}, {sh_safe}")
                lines.append(f"  {sh_dir} = select i1 {is_neg}, i{op_w} {sh_l}, i{op_w} {sh_r}")
                lines.append(f"  {res} = select i1 {cmp}, i{op_w} 0, i{op_w} {sh_dir}")
            else:
                b_ext = resize_val(b_val, cmp_w, False)
                cmp = next_ssa("sc")
                sh_amt = resize_val((b_ext, cmp_w), op_w, False)
                sh_safe = next_ssa("ssafe")
                sh = next_ssa("sv")
                lines.append(f"  {cmp} = icmp uge i{cmp_w} {b_ext}, {op_w}")
                lines.append(f"  {sh_safe} = select i1 {cmp}, i{op_w} 0, i{op_w} {sh_amt}")
                if t in ("$shl", "$sshl"):
                    lines.append(f"  {sh} = shl i{op_w} {a_r}, {sh_safe}")
                    res = next_ssa("sr")
                    lines.append(f"  {res} = select i1 {cmp}, i{op_w} 0, i{op_w} {sh}")
                elif t == "$sshr" and a_s:
                    lines.append(f"  {sh} = ashr i{op_w} {a_r}, {sh_safe}")
                    sign_fill = next_ssa("sf")
                    lines.append(f"  {sign_fill} = ashr i{op_w} {a_r}, {op_w - 1}")
                    res = next_ssa("sr")
                    lines.append(f"  {res} = select i1 {cmp}, i{op_w} {sign_fill}, i{op_w} {sh}")
                else:
                    lines.append(f"  {sh} = lshr i{op_w} {a_r}, {sh_safe}")
                    res = next_ssa("sr")
                    lines.append(f"  {res} = select i1 {cmp}, i{op_w} 0, i{op_w} {sh}")
            lines.append(f"  {y_var} = or i{y_w} {res}, 0" if op_w == y_w else f"  {y_var} = trunc i{op_w} {res} to i{y_w}")
        elif t in ("$eq", "$ne", "$eqx", "$nex", "$lt", "$le", "$gt", "$ge"):
            a_s = parse_param_int(cell.parameters.get("A_SIGNED", 0)) != 0
            b_s = parse_param_int(cell.parameters.get("B_SIGNED", 0)) != 0
            is_s = a_s and b_s
            a_val = assemble_bits(cell.connections["A"])
            b_val = assemble_bits(cell.connections["B"])
            cmp_w = max(a_val[1], b_val[1])
            a_r = resize_val(a_val, cmp_w, is_s)
            b_r = resize_val(b_val, cmp_w, is_s)
            pred_map = {
                "$eq": "eq",
                "$eqx": "eq",
                "$ne": "ne",
                "$nex": "ne",
                "$lt": "slt" if is_s else "ult",
                "$le": "sle" if is_s else "ule",
                "$gt": "sgt" if is_s else "ugt",
                "$ge": "sge" if is_s else "uge",
            }
            c1 = next_ssa("cmp")
            lines.append(f"  {c1} = icmp {pred_map[t]} i{cmp_w} {a_r}, {b_r}")
            lines.append(f"  {y_var} = or i1 {c1}, 0" if y_w == 1 else f"  {y_var} = zext i1 {c1} to i{y_w}")
        elif t in ("$logic_and", "$logic_or"):
            a_val = assemble_bits(cell.connections["A"])
            b_val = assemble_bits(cell.connections["B"])
            ca, cb, c1 = next_ssa("la"), next_ssa("lb"), next_ssa("lc")
            lines.append(f"  {ca} = icmp ne i{a_val[1]} {a_val[0]}, 0")
            lines.append(f"  {cb} = icmp ne i{b_val[1]} {b_val[0]}, 0")
            lines.append(f"  {c1} = {'and' if t == '$logic_and' else 'or'} i1 {ca}, {cb}")
            lines.append(f"  {y_var} = or i1 {c1}, 0" if y_w == 1 else f"  {y_var} = zext i1 {c1} to i{y_w}")
        elif t in ("$logic_not", "$reduce_or", "$reduce_bool", "$reduce_and"):
            a_val = assemble_bits(cell.connections["A"])
            c1 = next_ssa("red")
            if t == "$logic_not":
                lines.append(f"  {c1} = icmp eq i{a_val[1]} {a_val[0]}, 0")
            elif t in ("$reduce_or", "$reduce_bool"):
                lines.append(f"  {c1} = icmp ne i{a_val[1]} {a_val[0]}, 0")
            else:
                lines.append(f"  {c1} = icmp eq i{a_val[1]} {a_val[0]}, -1")
            lines.append(f"  {y_var} = or i1 {c1}, 0" if y_w == 1 else f"  {y_var} = zext i1 {c1} to i{y_w}")
        elif t in ("$reduce_xor", "$reduce_xnor"):
            a_bits = cell.connections["A"]
            if len(a_bits) == 1:
                cur = assemble_bits([a_bits[0]])[0]
            elif len(a_bits) <= 64:
                a_val = assemble_bits(a_bits)
                cw = 32 if len(a_bits) <= 32 else 64
                a_ext = resize_val(a_val, cw, False)
                pc = next_ssa("pop")
                cur = next_ssa("par")
                lines.append(f"  {pc} = call i{cw} @llvm.ctpop.i{cw}(i{cw} {a_ext})")
                lines.append(f"  {cur} = trunc i{cw} {pc} to i1")
            else:
                cur = assemble_bits([a_bits[0]])[0]
                for b in a_bits[1:]:
                    nxt = next_ssa("rx")
                    lines.append(f"  {nxt} = xor i1 {cur}, {assemble_bits([b])[0]}")
                    cur = nxt
            if t == "$reduce_xnor":
                nxt = next_ssa("rxn")
                lines.append(f"  {nxt} = xor i1 {cur}, 1")
                cur = nxt
            lines.append(f"  {y_var} = or i1 {cur}, 0" if y_w == 1 else f"  {y_var} = zext i1 {cur} to i{y_w}")
        elif t == "$not":
            a_s = parse_param_int(cell.parameters.get("A_SIGNED", 0)) != 0
            a_r = resize_val(assemble_bits(cell.connections["A"]), y_w, a_s)
            lines.append(f"  {y_var} = xor i{y_w} {a_r}, -1")
        elif t == "$mux":
            a_r = resize_val(assemble_bits(cell.connections["A"]), y_w, False)
            b_r = resize_val(assemble_bits(cell.connections["B"]), y_w, False)
            s_val = assemble_bits(cell.connections["S"])
            lines.append(f"  {y_var} = select i1 {s_val[0]}, i{y_w} {b_r}, i{y_w} {a_r}")
        elif t == "$pmux":
            b_bits = cell.connections["B"]
            s_bits = cell.connections["S"]
            cur = resize_val(assemble_bits(cell.connections["A"]), y_w, False)
            for k, sb in enumerate(s_bits):
                sk = assemble_bits([sb])[0]
                bk = assemble_bits(b_bits[k * y_w : (k + 1) * y_w])[0]
                nxt = y_var if k == len(s_bits) - 1 else next_ssa("pm")
                lines.append(f"  {nxt} = select i1 {sk}, i{y_w} {bk}, i{y_w} {cur}")
                cur = nxt
        elif t == "$slice":
            offset = parse_param_int(cell.parameters.get("OFFSET", 0))
            v, _ = assemble_bits(cell.connections["A"][offset : offset + y_w])
            lines.append(f"  {y_var} = or i{y_w} {v}, 0")
        elif t == "$concat":
            v, _ = assemble_bits(cell.connections["A"] + cell.connections["B"])
            lines.append(f"  {y_var} = or i{y_w} {v}, 0")
        else:
            raise ValueError(f"Unsupported combinational cell in {backend_label} mode: {t} ({cell.name})")

        self.bind_bits(y_bits, y_var, y_w)
