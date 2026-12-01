"""Typeset the editable HTML manuscript as a preprint PDF with Typst.

paper/manuscript.html is the single source of the text. This script converts its small, fixed subset of
HTML (title block, abstract, sections, headings, paragraphs, lists, captioned tables and figures, links and
source-data notes) to Typst markup and compiles it with fonts embedded in Typst (Libertinus Serif and
DejaVu Sans Mono), so the PDF is identical on any machine. The figures are embedded from their vector PDFs.
Relative evidence links resolve at the commit named by the manuscript's evidence-snapshot link. Any element
outside the supported subset stops the build rather than being dropped silently.

    python run.py paper
"""
import re
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlsplit
import xml.etree.ElementTree as ET
import typst

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/"paper"
SOURCE,DEST=PAPER/"manuscript.html",PAPER/"sequencing_allocation.pdf"
SPECIAL=set("\\#*_$@<>[]`~/=+-")  # characters with meaning in Typst markup
SPACE=re.compile(r"[ \t\r\n]+")   # HTML whitespace; non-breaking spaces are kept

STYLE=r"""
#set document(title: TITLE, author: AUTHOR, date: DATE)
#set page(paper: "us-letter", margin: (x: 0.85in, top: 0.85in, bottom: 0.8in), numbering: "1",
  header: context {
    if counter(page).get().first() > 1 {
      set text(size: 8pt, fill: luma(105))
      grid(columns: (1fr, auto), RUNNING, STATUS)
      v(-0.45em)
      line(length: 100%, stroke: 0.4pt + luma(190))
    }
  })
#set text(font: "Libertinus Serif", size: 10pt, fill: luma(15), lang: "en", number-type: "lining")
#set par(justify: true, leading: 0.58em, spacing: 0.88em)
#show raw: set text(font: "DejaVu Sans Mono", size: 0.84em)
#show link: set text(fill: rgb("#1f4e79"))
#set heading(numbering: "1.1")
#show heading: set text(hyphenate: false)
#show heading: set par(justify: false)
#show heading.where(level: 1): set text(size: 12pt, weight: "bold")
#show heading.where(level: 1): set block(above: 1.6em, below: 0.85em)
#show heading.where(level: 2): set text(size: 10.5pt, weight: "bold")
#show heading.where(level: 2): set block(above: 1.3em, below: 0.7em)
#set list(indent: 0.3em, body-indent: 0.6em, spacing: 0.7em)
#set figure(numbering: none, placement: top, gap: 0.8em)
#show figure: set block(breakable: false)
#show figure.caption: it => {
  set text(size: 8.6pt, fill: luma(35))
  set par(justify: true, leading: 0.5em)
  set align(left)
  it.body
}
#set footnote.entry(separator: line(length: 25%, stroke: 0.4pt + luma(150)), gap: 0.45em, clearance: 0.9em)
#show footnote.entry: set text(size: 8pt)
#show footnote.entry: set par(justify: false, leading: 0.45em)
#show footnote.entry: it => {
  let n = numbering(it.note.numbering, ..counter(footnote).at(it.note.location()))
  h(it.indent)
  link(it.note.location(), super(n))
  h(0.35em)
  it.note.body
}
"""
TABLE_STYLE="set text(size: 8.6pt, number-width: \"tabular\")\n    set par(justify: false, leading: 0.48em)"


def esc(text):
    """Escape text for Typst markup, after collapsing HTML whitespace."""
    return "".join("\\"+c if c in SPECIAL else c for c in SPACE.sub(" ",text or ""))


def string(text):
    return '"'+text.replace("\\","\\\\").replace('"','\\"')+'"'


def plain(e):
    """Text content with line breaks read as spaces (used for the PDF title and raw code)."""
    def text(x):return (x.text or "")+"".join((" " if c.tag=="br" else text(c))+(c.tail or "") for c in x)
    return SPACE.sub(" ",text(e)).strip()


class Converter:
    def __init__(self,doc):
        snapshot=doc.find(".//a[@id='evidence-snapshot']").attrib["href"]
        # The HTML keeps offline paths; the standalone PDF resolves them at the cited evidence commit.
        self.base=snapshot.replace("/tree/","/blob/")+"/paper/manuscript.html"
        self.labels={e.attrib["id"] for e in doc.iter() if "id" in e.attrib}

    def href(self,value):
        if value.startswith("#"):
            if value[1:] not in self.labels:raise ValueError(f"Missing link target {value}")
            return f"<{value[1:]}>"
        target=urlsplit(urljoin(self.base,value))
        # Link to the table itself so access does not depend on GitHub's CSV preview.
        if target.netloc=="github.com" and "/blob/" in target.path and target.path.endswith(".csv"):
            target=target._replace(netloc="raw.githubusercontent.com",path=target.path.replace("/blob/","/",1))
        return string(target.geturl())

    def inline(self,e,where):
        """Convert an element's mixed content. Source notes become footnotes in body text, plain text in captions."""
        out=[esc(e.text)]
        for c in e:
            tag,cls=c.tag,c.attrib.get("class","")
            if tag=="span" and "source" in cls and where=="body":
                out[-1]=out[-1].rstrip();item=f"#footnote[{self.inline(c,'note').strip()}];"
            elif tag=="span" and "refnum" in cls:
                item=f"#box(width: 2.1em)[{self.inline(c,where)}];";c.tail=(c.tail or "").lstrip()
            elif tag=="span":item=self.inline(c,where)
            elif tag=="a":item=f"#link({self.href(c.attrib['href'])})[{self.inline(c,where)}];"
            elif tag in ("b","strong"):item=f"#strong[{self.inline(c,where)}];"
            elif tag in ("i","em"):item=f"#emph[{self.inline(c,where)}];"
            elif tag=="sup":item=f"#super[{self.inline(c,where)}];"
            elif tag=="sub":item=f"#sub[{self.inline(c,where)}];"
            elif tag=="code":item=f"#raw({string(plain(c))});"
            elif tag=="br":item="#linebreak();"
            else:raise ValueError(f"Unsupported inline element <{tag}>")
            out+= [item,esc(c.tail)]
        text="".join(out).strip()
        return re.sub(r"^(\d+)\.(\s)",r"\1\\.\2",text)  # never start an enumerated list

    def label(self,e):
        return f" <{e.attrib['id']}>" if "id" in e.attrib else ""

    def figure(self,e,floating):
        """Main-text figures float to the top of a page unless data-placement says otherwise; supplementary
        ones stay under their own headings."""
        caption=e.find("figcaption");table=e.find("table")
        where=e.attrib.get("data-placement","top" if floating else "none")
        if where not in ("top","bottom","auto","none"):raise ValueError(f"Unknown placement {where}")
        place="" if where=="top" else f"  placement: {where},\n"
        if table is None:
            img=e.find("img");path=(PAPER/img.attrib["src"]).with_suffix(".pdf")
            if not path.is_file():raise FileNotFoundError(path)
            body=(f"image({string('/'+path.relative_to(ROOT).as_posix())}, width: 100%, "
                  f"alt: {string(img.attrib.get('alt',''))})")
            return f"#figure(\n  {body},\n{place}  caption: [{self.inline(caption,'caption')}],\n){self.label(e)}\n\n"
        return (f"#figure(\n  kind: table,\n{place}  caption: figure.caption(position: top)[{self.inline(caption,'caption')}],\n"
                f"  {{\n    {TABLE_STYLE}\n    {self.table(table)}\n  }}\n){self.label(e)}\n\n")

    def table(self,t):
        head=t.findall("./thead/tr");groups=[g.findall("./tr") for g in t.findall("./tbody")]
        columns=t.attrib["data-columns"].split()
        cells,rules=[],["table.hline(y: 0, stroke: 0.8pt)"]
        occupied=set()  # (row, column) slots covered by an earlier rowspan
        def emit(row_index,row,header):
            column=0
            for cell in row:
                while (row_index,column) in occupied:column+=1
                span,rows=int(cell.attrib.get("colspan",1)),int(cell.attrib.get("rowspan",1))
                for r in range(row_index,row_index+rows):
                    for c in range(column,column+span):occupied.add((r,c))
                text=self.inline(cell,"cell")
                text=f"#strong[{text}]" if header else text
                options=[f"colspan: {span}"]*(span>1)+[f"rowspan: {rows}"]*(rows>1)
                if header and span>1:
                    rules.append(f"table.hline(y: {row_index+1}, start: {column}, end: {column+span}, stroke: 0.4pt)")
                cells.append(f"table.cell({', '.join(options)})[{text}]" if options else f"[{text}]")
                column+=span
        for i,row in enumerate(head):emit(i,row,True)
        rules.append(f"table.hline(y: {len(head)}, stroke: 0.5pt)")
        y=len(head)
        for k,group in enumerate(groups):
            if k:rules.append(f"table.hline(y: {y}, stroke: 0.4pt)")
            for row in group:emit(y,row,False);y+=1
        rules.append(f"table.hline(y: {y}, stroke: 0.8pt)")
        header=cells[:sum(len(r) for r in head)];body=cells[len(header):]
        align="("+", ".join(t.attrib.get("data-align","left"+" center"*(len(columns)-1)).split())+")"
        return (f"table(columns: ({', '.join(columns)}), stroke: none, inset: (x: 5pt, y: 3.3pt), align: {align},\n      "
                +",\n      ".join(rules+[f"table.header({', '.join(header)})"]+body)+")")

    def section(self,s,first_supplement):
        cls=s.attrib.get("class","").split();numbered="unnumbered" not in cls
        out=["#pagebreak(weak: true)\n\n"] if first_supplement else []
        if "references" in cls:out.append("#[\n#set text(size: 8.6pt)\n#set par(justify: false, hanging-indent: 2.1em, leading: 0.45em, spacing: 0.55em)\n\n")
        for e in s:
            tag=e.tag
            if tag in ("h2","h3"):
                level=2 if tag=="h3" else 1;key=s if tag=="h2" else e
                option="" if numbered else ", numbering: none"
                out.append(f"#heading(level: {level}{option})[{self.inline(e,'cell')}]{self.label(key)}\n\n")
            elif tag=="p":out.append(self.inline(e,"body")+self.label(e)+"\n\n")
            elif tag=="ul":out.append("".join(f"- {self.inline(li,'body')}\n" for li in e)+"\n")
            elif tag=="figure":out.append(self.figure(e,"supplement" not in cls))
            else:raise ValueError(f"Unsupported block element <{tag}> in section {s.attrib.get('id')}")
        if "references" in cls:out.append("]\n\n")
        return "".join(out)

    def document(self,doc):
        main=doc.find(".//main");header=main.find("header")
        meta={m.attrib["name"]:m.attrib["content"] for m in doc.findall(".//head/meta[@name]")}
        title=plain(header.find("h1"));day=date.fromisoformat(meta["date"])
        notes=[self.inline(p,"cell") for p in header.findall("p[@class='note']")]
        style=(STYLE.replace("TITLE",string(title)).replace("AUTHOR",string(meta["author"]))
               .replace("DATE",f"datetime(year: {day.year}, month: {day.month}, day: {day.day})")
               .replace("RUNNING",f"[{esc(meta['running-head'])}]").replace("STATUS",f"[Preprint · {day:%B %Y}]"))
        out=[style,
             "#align(center)[\n  #block(width: 94%)[\n    #set par(justify: false, leading: 0.48em)\n"
             f"    #text(size: 16.5pt, weight: \"bold\", hyphenate: false)[{self.inline(header.find('h1'),'cell')}]\n  ]\n"
             f"  #v(1.0em)\n  #text(size: 11.5pt)[{self.inline(header.find('p[@class=\"byline\"]'),'cell')}]\n  #v(0.35em)\n"
             f"  #text(size: 8.8pt, fill: luma(85))[{' #linebreak() '.join(notes)}]\n]{self.label(header)}\n\n"]
        sections=main.findall("section");supplement_seen=False
        for s in sections:
            cls=s.attrib.get("class","").split()
            if "abstract" in cls:
                paragraphs="\n\n".join(f"    {self.inline(p,'body')}" for p in s.findall("p"))
                out.append("#v(1.1em)\n#align(center)[\n  #block(width: 88%)[\n    #set align(left)\n    #set text(size: 9.3pt)\n"
                           "    #set par(leading: 0.55em, spacing: 0.8em)\n"
                           f"    #align(center, text(size: 9.3pt, weight: \"bold\")[{self.inline(s.find('h2'),'cell')}])\n"
                           f"    #v(0.2em)\n{paragraphs}\n  ]\n]{self.label(s)}\n\n")
                continue
            first="supplement" in cls and not supplement_seen;supplement_seen|="supplement" in cls
            out.append(self.section(s,first))
        if len(sections)+1!=len(list(main)):raise ValueError("Only one header and sections may appear in <main>")
        return "".join(out)


def main():
    doc=ET.parse(SOURCE)
    source=Converter(doc).document(doc)
    cache=ROOT/".cache";cache.mkdir(exist_ok=True)
    (cache/"manuscript.typ").write_text(source,encoding="utf8")  # generated markup, kept for inspection
    pdf=typst.compile(source.encode("utf8"),root=str(ROOT))
    DEST.write_bytes(pdf)
    print(f"Rendered {DEST.relative_to(ROOT).as_posix()} ({len(pdf):,} bytes) with Typst; markup in .cache/manuscript.typ",flush=True)


if __name__=="__main__":main()
