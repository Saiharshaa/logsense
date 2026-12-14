from logsense import datasets, llm

BGL_LINES = [
    "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO "
    "instruction cache parity error corrected",
    "KERNDTLB 1118536327 2005.06.11 R30-M0-N9-C:J16-U01 2005-06-11-17.32.07.581048 R30-M0-N9-C:J16-U01 RAS KERNEL "
    "FATAL data TLB error interrupt",
]


def test_bgl_labels_are_stripped(tmp_path):
    (tmp_path / "BGL.log").write_text("\n".join(BGL_LINES * 4) + "\n")  # 8 lines -> 2 windows of 4
    ss = datasets.load_bgl(tmp_path, n=10, window=4)
    assert len(ss) == 2 and all(s.label == 1 and s.categories == ["KERNDTLB"] for s in ss)
    for s in ss:
        for line in s.lines:
            assert not line.startswith(("-", "KERNDTLB")), line  # the label token never reaches a model
        rendered = llm.render(s)
        assert "KERNDTLB" not in rendered and "RAS KERNEL FATAL" in rendered


def test_render_collapses_repeats_and_caps():
    s = datasets.Session("x", "BGL", [BGL_LINES[0].partition(" ")[2]] * 5, 0)
    assert "(x5)" in llm.render(s)
    long = datasets.Session("y", "HDFS", [f"081109 203615 148 INFO dfs.X: msg {i}" for i in range(500)], 0)
    out = llm.render(long)
    assert "lines omitted" in out and out.count("\n") <= llm.MAX_LINES + 1


def test_chronological_split():
    ss = [datasets.Session(str(i), "BGL", [], 0, [], order=i) for i in (5, 1, 3, 2, 4, 0)]
    tr, te = datasets.split(ss, 0.5)
    assert max(s.order for s in tr) < min(s.order for s in te)
