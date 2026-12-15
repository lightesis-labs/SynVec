"""Nhân chấm điểm 8 bit dùng tensor core (lệnh mma int8) viết thẳng bằng PTX.

Cho ra CÙNG điểm nguyên với nhân dot4 trong kernels.score_source (cả hai cộng số nguyên, không phụ thuộc thứ tự
cộng) nên đổi nhân không đổi kết quả. Khác nhau chỉ ở tốc độ: nhân dot4 phải nhân từng cặp (hàng, câu) bằng lõi
CUDA, còn ở đây mỗi warp chấm 16 hàng x 8 câu bằng một lệnh mma, nên thêm câu vào lượt gần như không tốn thêm: lượt
16 câu chỉ còn bị giới hạn bởi băng thông đọc mã.

Bố cục dữ liệu giữ nguyên (mã [words, pitch], mỗi từ 4 chiều int8; câu [w, words]; điểm câu j ở o[j * pitch + hàng];
cột lọc [ncols, pitch]; biên [w, ncols, 2]). Một từ 32 bit của một hàng chính là một thanh ghi của mảnh A của lệnh
m16n8k32, nên không cần xếp lại dữ liệu trên card.

An toàn như các nhân khác: độ dài mỗi vùng nhớ được truyền vào và kiểm một lần ở đầu nhân; sai thì ghi lỗi 1 (chỉ số
ngoài vùng) vào ô trạng thái chung chứ không đọc/ghi bậy. Hàng không thoả bộ lọc của câu nào thì điểm LOWEST, và cả
warp 16 hàng bị mọi câu loại thì không đọc mã (giống nhân dot4).
"""

LOWEST = -2147483647
MIN_ARCH = 80                  # mma.m16n8k32 int8 cần sm_80 (Ampere) trở lên


class _Regs:
    """Cấp thanh ghi PTX theo kiểu; khai báo đúng số đã cấp ở cuối."""

    def __init__(self):
        self.n = {"r": 0, "d": 0, "p": 0}

    def _new(self, kind):
        name = f"%{kind}{self.n[kind]}"
        self.n[kind] += 1
        return name

    def r(self):
        return self._new("r")

    def d(self):
        return self._new("d")

    def p(self):
        return self._new("p")

    def declare(self):
        return (f"    .reg .b32 %r<{self.n['r'] + 1}>;\n    .reg .b64 %d<{self.n['d'] + 1}>;\n"
                f"    .reg .pred %p<{self.n['p'] + 1}>;\n")


def source(w):
    """PTX của nhân chấm w câu (w trong kernels.WIDTHS). Nhân tên mmascore{w}; tham số:
    v, q, o, cols, bounds, status (con trỏ), lv, lq, lo, lc, lb (số phần tử mỗi vùng, u64), words, pitch, ncols, used."""
    if w < 1 or w > 32:
        raise ValueError("số câu mỗi lượt phải từ 1 đến 32")
    tiles = -(-w // 8)
    R, out = _Regs(), []

    def emit(line):
        out.append("    " + line)

    # --- tham số
    pv, pq, po, pc, pb, ps = (R.d() for _ in range(6))
    lv, lq, lo, lc, lb = (R.d() for _ in range(5))
    for reg, name in zip((pv, pq, po, pc, pb, ps, lv, lq, lo, lc, lb),
                         ("v", "q", "o", "cols", "bounds", "status", "lv", "lq", "lo", "lc", "lb")):
        emit(f"ld.param.u64 {reg}, [p_{name}];")
    words, pitch, ncols, used = (R.r() for _ in range(4))
    for reg, name in zip((words, pitch, ncols, used), ("words", "pitch", "ncols", "used")):
        emit(f"ld.param.u32 {reg}, [p_{name}];")
    # --- vị trí warp; warp nằm ngoài các hàng dùng thì thoát (đồng nhất trong warp)
    t0, t1, gtid, lane, row0 = (R.r() for _ in range(5))
    emit(f"mov.u32 {t0}, %ntid.x;")
    emit(f"mov.u32 {t1}, %ctaid.x;")
    emit(f"mov.u32 {lane}, %tid.x;")
    emit(f"mad.lo.u32 {gtid}, {t1}, {t0}, {lane};")
    emit(f"and.b32 {lane}, {gtid}, 31;")
    emit(f"shr.u32 {row0}, {gtid}, 5;")
    emit(f"shl.b32 {row0}, {row0}, 4;")
    p = R.p()
    emit(f"setp.ge.u32 {p}, {row0}, {used};")
    emit(f"@{p} bra DONE;")
    # --- kiểm độ dài các vùng nhớ một lần (mọi chỉ số bên dưới nằm trong các giới hạn này)
    t64, u64_ = R.d(), R.d()
    emit(f"setp.gt.u32 {p}, {used}, {pitch};")
    emit(f"@{p} bra BAD;")
    emit(f"mul.wide.u32 {t64}, {words}, {pitch};")
    emit(f"setp.gt.u64 {p}, {t64}, {lv};")
    emit(f"@{p} bra BAD;")
    emit(f"mul.wide.u32 {t64}, {words}, {w};")
    emit(f"setp.gt.u64 {p}, {t64}, {lq};")
    emit(f"@{p} bra BAD;")
    emit(f"mul.wide.u32 {t64}, {pitch}, {w - 1};")
    emit(f"cvt.u64.u32 {u64_}, {used};")
    emit(f"add.u64 {t64}, {t64}, {u64_};")
    emit(f"setp.gt.u64 {p}, {t64}, {lo};")
    emit(f"@{p} bra BAD;")
    emit(f"mul.wide.u32 {t64}, {ncols}, {pitch};")
    emit(f"setp.gt.u64 {p}, {t64}, {lc};")
    emit(f"@{p} bra BAD;")
    emit(f"mul.wide.u32 {t64}, {ncols}, {2 * w};")
    emit(f"setp.gt.u64 {p}, {t64}, {lb};")
    emit(f"@{p} bra BAD;")
    # --- hàng của luồng: g (hàng A), g + 8 (hàng B); hàng ngoài `used` dùng bản kẹp để đọc không ra ngoài vùng
    g, tig, rowa, rowb, last, ra, rb = (R.r() for _ in range(7))
    emit(f"shr.u32 {g}, {lane}, 2;")
    emit(f"and.b32 {tig}, {lane}, 3;")
    emit(f"add.u32 {rowa}, {row0}, {g};")
    emit(f"add.u32 {rowb}, {rowa}, 8;")
    emit(f"sub.u32 {last}, {used}, 1;")
    emit(f"min.u32 {ra}, {rowa}, {last};")
    emit(f"min.u32 {rb}, {rowb}, {last};")
    va_ok, vb_ok = R.p(), R.p()
    emit(f"setp.lt.u32 {va_ok}, {rowa}, {used};")
    emit(f"setp.lt.u32 {vb_ok}, {rowb}, {used};")

    # --- cờ "bị loại" cho (hàng A, hàng B) x các câu của luồng này: câu j = 8 * tile + 2 * tig + e
    slots = [(t, e) for t in range(tiles) for e in range(2)]
    bad_a, bad_b, jv, jbase = {}, {}, {}, {}
    j_of = {}
    for t, e in slots:
        j = R.r()
        emit(f"shl.b32 {j}, {tig}, 1;")
        emit(f"add.u32 {j}, {j}, {8 * t + e};")
        j_of[(t, e)] = j
        jv[(t, e)] = R.p()
        emit(f"setp.lt.u32 {jv[(t, e)]}, {j}, {w};")
        bad_a[(t, e)], bad_b[(t, e)] = R.p(), R.p()
        emit(f"not.pred {bad_a[(t, e)]}, {jv[(t, e)]};")       # câu không có (đệm) coi như bị loại
        emit(f"not.pred {bad_b[(t, e)]}, {jv[(t, e)]};")
        jb = R.d()
        emit(f"mul.wide.u32 {jb}, {j}, {ncols};")
        emit(f"shl.b64 {jb}, {jb}, 3;")
        emit(f"add.u64 {jb}, {jb}, {pb};")                    # &bounds[j * ncols * 2]
        jbase[(t, e)] = jb
    # cột lọc: x = cols[c * pitch + hàng]; mỗi vòng c tiến pitch phần tử
    ca, cb_, cstep = R.d(), R.d(), R.d()
    emit(f"cvt.u64.u32 {ca}, {ra};")
    emit(f"cvt.u64.u32 {cb_}, {rb};")
    emit(f"shl.b64 {ca}, {ca}, 2;")
    emit(f"shl.b64 {cb_}, {cb_}, 2;")
    emit(f"add.u64 {ca}, {ca}, {pc};")
    emit(f"add.u64 {cb_}, {cb_}, {pc};")
    emit(f"mul.wide.u32 {cstep}, {pitch}, 4;")
    c = R.r()
    emit(f"mov.u32 {c}, 0;")
    emit("FILTER:")
    emit(f"setp.ge.u32 {p}, {c}, {ncols};")
    emit(f"@{p} bra FILTER_END;")
    xa, xb, lo_, hi_ = R.r(), R.r(), R.r(), R.r()
    emit(f"ld.global.s32 {xa}, [{ca}];")
    emit(f"ld.global.s32 {xb}, [{cb_}];")
    q1 = R.p()
    for key in slots:
        emit(f"@{jv[key]} ld.global.s32 {lo_}, [{jbase[key]}];")
        emit(f"@{jv[key]} ld.global.s32 {hi_}, [{jbase[key]}+4];")
        for x, bad in ((xa, bad_a[key]), (xb, bad_b[key])):
            emit(f"setp.lt.s32 {q1}, {x}, {lo_};")
            emit(f"or.pred {bad}, {bad}, {q1};")
            emit(f"setp.gt.s32 {q1}, {x}, {hi_};")
            emit(f"or.pred {bad}, {bad}, {q1};")
        emit(f"add.u64 {jbase[key]}, {jbase[key]}, 8;")
    emit(f"add.u64 {ca}, {ca}, {cstep};")
    emit(f"add.u64 {cb_}, {cb_}, {cstep};")
    emit(f"add.u32 {c}, {c}, 1;")
    emit("bra FILTER;")
    emit("FILTER_END:")
    # còn hàng nào trong 16 hàng của warp được ít nhất một câu giữ lại?
    alive, nb = R.p(), R.p()
    emit(f"setp.ne.u32 {alive}, {t0}, {t0};")        # sai
    for key in slots:
        for bad in (bad_a[key], bad_b[key]):
            emit(f"not.pred {nb}, {bad};")
            emit(f"or.pred {alive}, {alive}, {nb};")
    any_alive = R.p()
    emit(f"vote.sync.any.pred {any_alive}, {alive}, 0xffffffff;")

    # --- tích luỹ
    acc = {(t, i): R.r() for t in range(tiles) for i in range(4)}
    for reg in acc.values():
        emit(f"mov.u32 {reg}, 0;")
    emit(f"@!{any_alive} bra STORE;")
    # con trỏ mảnh A: từ (k8 + tig) của hàng A / B; từ (k8 + tig + 4) cách 16 * pitch byte
    step, half = R.d(), R.d()
    emit(f"mul.wide.u32 {step}, {pitch}, 32;")
    emit(f"mul.wide.u32 {half}, {pitch}, 16;")
    pa0, pb0, pa1, pb1 = (R.d() for _ in range(4))
    emit(f"mul.wide.u32 {pa0}, {tig}, {pitch};")
    emit(f"cvt.u64.u32 {t64}, {ra};")
    emit(f"add.u64 {pa0}, {pa0}, {t64};")
    emit(f"shl.b64 {pa0}, {pa0}, 2;")
    emit(f"add.u64 {pa0}, {pa0}, {pv};")
    emit(f"mul.wide.u32 {pb0}, {tig}, {pitch};")
    emit(f"cvt.u64.u32 {t64}, {rb};")
    emit(f"add.u64 {pb0}, {pb0}, {t64};")
    emit(f"shl.b64 {pb0}, {pb0}, 2;")
    emit(f"add.u64 {pb0}, {pb0}, {pv};")
    emit(f"add.u64 {pa1}, {pa0}, {half};")
    emit(f"add.u64 {pb1}, {pb0}, {half};")
    # con trỏ mảnh B của từng ô: q[(8 * t + g) * words + k8 + tig]; chỉ có khi câu đó tồn tại (g < w - 8 * t)
    qptr, qok = {}, {}
    for t in range(tiles):
        n = R.r()
        emit(f"add.u32 {n}, {g}, {8 * t};")
        qok[t] = R.p()
        emit(f"setp.lt.u32 {qok[t]}, {n}, {w};")
        qptr[t] = R.d()
        emit(f"mul.wide.u32 {qptr[t]}, {n}, {words};")
        emit(f"cvt.u64.u32 {t64}, {tig};")
        emit(f"add.u64 {qptr[t]}, {qptr[t]}, {t64};")
        emit(f"shl.b64 {qptr[t]}, {qptr[t]}, 2;")
        emit(f"add.u64 {qptr[t]}, {qptr[t]}, {pq};")
    k8, wa, wb = R.r(), R.r(), R.r()
    pa_ok, pb_ok = R.p(), R.p()
    a = [R.r() for _ in range(4)]
    b = {(t, i): R.r() for t in range(tiles) for i in range(2)}
    emit(f"mov.u32 {k8}, 0;")
    emit("LOOP:")
    emit(f"setp.ge.u32 {p}, {k8}, {words};")
    emit(f"@{p} bra STORE;")
    emit(f"add.u32 {wa}, {k8}, {tig};")
    emit(f"add.u32 {wb}, {wa}, 4;")
    emit(f"setp.lt.u32 {pa_ok}, {wa}, {words};")
    emit(f"setp.lt.u32 {pb_ok}, {wb}, {words};")
    for reg in a:
        emit(f"mov.u32 {reg}, 0;")
    emit(f"@{pa_ok} ld.global.nc.u32 {a[0]}, [{pa0}];")
    emit(f"@{pa_ok} ld.global.nc.u32 {a[1]}, [{pb0}];")
    emit(f"@{pb_ok} ld.global.nc.u32 {a[2]}, [{pa1}];")
    emit(f"@{pb_ok} ld.global.nc.u32 {a[3]}, [{pb1}];")
    for t in range(tiles):
        b0, b1 = b[(t, 0)], b[(t, 1)]
        emit(f"mov.u32 {b0}, 0;")
        emit(f"mov.u32 {b1}, 0;")
        both0, both1 = R.p(), R.p()
        emit(f"and.pred {both0}, {pa_ok}, {qok[t]};")
        emit(f"and.pred {both1}, {pb_ok}, {qok[t]};")
        emit(f"@{both0} ld.global.nc.u32 {b0}, [{qptr[t]}];")
        emit(f"@{both1} ld.global.nc.u32 {b1}, [{qptr[t]}+16];")
        emit(f"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
             f"{{{acc[(t, 0)]}, {acc[(t, 1)]}, {acc[(t, 2)]}, {acc[(t, 3)]}}}, "
             f"{{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, {{{b0}, {b1}}}, "
             f"{{{acc[(t, 0)]}, {acc[(t, 1)]}, {acc[(t, 2)]}, {acc[(t, 3)]}}};")
        emit(f"add.u64 {qptr[t]}, {qptr[t]}, 32;")
    for reg in (pa0, pb0, pa1, pb1):
        emit(f"add.u64 {reg}, {reg}, {step};")
    emit(f"add.u32 {k8}, {k8}, 8;")
    emit("bra LOOP;")

    # --- ghi điểm: c0, c1 ở hàng A (câu 2 * tig + e), c2, c3 ở hàng B; hàng/câu bị loại ghi LOWEST
    emit("STORE:")
    for t, e in slots:
        j = j_of[(t, e)]
        addr, off, val = R.d(), R.d(), R.r()
        emit(f"mul.wide.u32 {addr}, {j}, {pitch};")
        emit(f"shl.b64 {addr}, {addr}, 2;")
        emit(f"add.u64 {addr}, {addr}, {po};")
        for row, ok, bad, reg in ((rowa, va_ok, bad_a[(t, e)], acc[(t, e)]),
                                  (rowb, vb_ok, bad_b[(t, e)], acc[(t, 2 + e)])):
            store = R.p()
            emit(f"and.pred {store}, {ok}, {jv[(t, e)]};")
            emit(f"cvt.u64.u32 {off}, {row};")
            emit(f"shl.b64 {off}, {off}, 2;")
            emit(f"add.u64 {off}, {off}, {addr};")
            emit(f"selp.b32 {val}, {LOWEST}, {reg}, {bad};")
            emit(f"@{store} st.global.s32 [{off}], {val};")
    emit("bra DONE;")
    emit("BAD:")
    emit(f"atom.global.max.u32 {R.r()}, [{ps}], 1;")
    emit("DONE:")
    emit("ret;")

    head = (".version 7.0\n.target sm_80\n.address_size 64\n"
            f".visible .entry mmascore{w}(\n"
            "    .param .u64 p_v, .param .u64 p_q, .param .u64 p_o, .param .u64 p_cols, .param .u64 p_bounds,\n"
            "    .param .u64 p_status, .param .u64 p_lv, .param .u64 p_lq, .param .u64 p_lo, .param .u64 p_lc,\n"
            "    .param .u64 p_lb, .param .u32 p_words, .param .u32 p_pitch, .param .u32 p_ncols, .param .u32 p_used)\n"
            "{\n")
    return head + R.declare() + "\n".join(out) + "\n}\n"
