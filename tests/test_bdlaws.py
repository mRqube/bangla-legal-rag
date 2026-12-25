"""Format seen on bdlaws.minlaw.gov.bd: title line above each heading, amendment markers."""
from app.chunking import section_chunks
from app.ingest import load_html
from app.normalize import normalize
from app.retriever import BM25Index

HTML = """<html><body><nav>Home Laws of Bangladesh</nav><div>
<p>নবম অধ্যায়</p><p>কমর্ঘন্টা ও ছুটি</p>
<p>দৈনিক কর্মঘণ্টা</p>
<p>১০০। কোন প্রাপ্তবয়স্ক শ্রমিক কোন প্রতিষ্ঠানে সাধারণতঃ দৈনিক আট ঘণ্টার অধিক সময় কাজ করিবেন না বা তাহাকে দিয়ে কাজ করানো যাইবে নাঃ</p>
<p>তবে শর্ত থাকে যে, ধারা ১০৮ এর বিধান সাপেক্ষে কোন প্রতিষ্ঠানে উক্তরূপ কোন শ্রমিক দৈনিক দশ ঘণ্টা পর্যন্ত ও কাজ করিতে পারিবেন।</p>
<p>উৎসব ছুটি</p>
<p>১১৮। (১) প্রত্যেক শ্রমিককে প্রতি পঞ্জিকা বৎসরে <span class="footnote" title="x"><sup>156</sup></span>[১৩ (তের)] দিনের মজুরীসহ উৎসব ছুটি মঞ্জুর করিতে হইবে।</p>
<p>(২) বিধি দ্বারা নির্ধারিতভাবে মালিক উক্ত ছুটির দিন ও তারিখ স্থির করিবেন। 157[***]</p>
<p>সেইফটি কমিটি গঠন</p>
<p>138[৯০ক।  (১) পঞ্চাশ বা তদূর্ধ্ব সংখ্যক শ্রমিক নিয়োজিত রহিয়াছেন এমন প্রত্যেক প্রতিষ্ঠানে বিধি দ্বারা নির্ধারিত পন্থায় সেইফটি কমিটি গঠন এবং উহাকে কার্যকর করিতে হইবে।]</p>
</div><div class="footnoteListAll"><li class="footnoteList">156 “১৩ (তের)” শব্দগুলি “এগার” শব্দের পরিবর্তে প্রতিস্থাপিত।</li></div></body></html>"""


def _pages(tmp_path):
    f = tmp_path / "act.html"
    f.write_text(HTML, encoding="utf-8")
    return load_html(f)


def test_html_split_by_section_including_amended_headings(tmp_path):
    pages = _pages(tmp_path)
    assert [p.section for p in pages] == [None, "১০০", "১১৮", "৯০ক"]
    assert "156[" not in pages[2].text and "[***]" not in pages[2].text
    assert "১৩ (তের)" in pages[2].text


def test_titles_come_from_line_above_and_leave_previous_section(tmp_path):
    chunks = section_chunks(_pages(tmp_path))
    by = {c.section: c for c in chunks}
    assert by["১০০"].title == "দৈনিক কর্মঘণ্টা"
    assert by["১১৮"].title == "উৎসব ছুটি"
    assert by["৯০ক"].title == "সেইফটি কমিটি গঠন"
    assert "উৎসব ছুটি" not in by["১০০"].text  # next section's title trimmed off


def test_retrieves_festival_leave(tmp_path):
    chunks = section_chunks(_pages(tmp_path))
    assert BM25Index(chunks).search("বছরে কত দিন উৎসব ছুটি?", 1)[0][0].section == "১১৮"


def test_normalize_strips_markers():
    assert normalize("বয়স 80[ ৬০ (ষাট) ] বত্সর") == "বয়স ৬০ (ষাট) বত্সর"


def test_footnotes_with_old_wording_are_dropped(tmp_path):
    text = " ".join(p.text for p in _pages(tmp_path))
    assert "এগার" not in text and "156" not in text and "১৩ (তের)" in text
