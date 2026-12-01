"""Typeset the editable HTML manuscript with ReportLab and embed its vector figures."""
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin
import xml.etree.ElementTree as ET
import reportlab
from pypdf import PdfReader,PdfWriter,Transformation
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph,Table,TableStyle

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/"paper"
W,H=letter
LEFT,WIDTH,TOP,BOTTOM=48,W-96,728,52
INK="#22353b";TEAL="#15505b"
fonts=Path(reportlab.__file__).resolve().parent/"fonts"
for name,file in [("Study","Vera.ttf"),("Study-Bold","VeraBd.ttf"),("Study-Oblique","VeraIt.ttf"),("Study-BoldOblique","VeraBI.ttf")]:
    pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
pdfmetrics.registerFontFamily("Study",normal="Study",bold="Study-Bold",italic="Study-Oblique",boldItalic="Study-BoldOblique")

def inline(e):
    text=escape(e.text or "")
    for child in e:
        s=inline(child)
        if child.tag=="a":
            url=escape(child.attrib["href"],quote=True)
            s=f'<a href="{url}" color="#116177"><u>{s}</u></a>'
        elif child.tag in ("b","i"):s=f"<{child.tag}>{s}</{child.tag}>"
        text+=s+escape(child.tail or "")
    return text

def para(content,font,size,leading,color=INK):
    return Paragraph(content,ParagraphStyle("study",fontName=font,fontSize=size,leading=leading,
                     textColor=colors.HexColor(color),alignment=TA_LEFT,allowWidows=0,allowOrphans=0))

def render(section,scale,canvas=None):
    y=TOP;placements=[]
    def item(obj,before=0,after=0):
        nonlocal y
        y-=before;_,height=obj.wrap(WIDTH,1500);y-=height
        if canvas:obj.drawOn(canvas,LEFT,y)
        y-=after
    for el in section:
        k=el.tag;sl=el.attrib.get("class","")
        if k=="h1":item(para(inline(el),"Times-Roman",31,33,TEAL),after=10)
        elif k=="h2":item(para(inline(el),"Times-Roman",24,26,TEAL),after=11)
        elif k=="h3":item(para(inline(el),"Study-Bold",11,14,TEAL),before=5,after=4)
        elif k=="p":
            if sl=="kicker":item(para(inline(el),"Study-Bold",8.2,11,TEAL),after=8)
            elif sl=="lead":item(para(inline(el),"Study",12.4,17,TEAL),after=9)
            elif sl=="ref":item(para(inline(el),"Study",8.4*scale,11.4*scale),after=4)
            else:item(para(inline(el),"Study",10.05*scale,14.45*scale),after=7)
        elif k=="table":
            rows=[]
            for row in el.findall(".//tr"):
                rows.append([para(inline(cell),"Study-Bold" if cell.tag=="th" else "Study",8.2*scale,11*scale) for cell in row])
            widths={3:(.30,.36,.34),4:(.31,.23,.23,.23)}[len(rows[0])]
            tab=Table(rows,colWidths=[WIDTH*fraction for fraction in widths])
            tab.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e5efec")),
                ("LINEBELOW",(0,0),(-1,-1),.4,colors.HexColor("#cbd9d5")),("VALIGN",(0,0),(-1,-1),"TOP"),
                ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
            item(tab,before=7,after=5)
        elif k=="figure":
            path=(PAPER/el.find("img").attrib["src"]).with_suffix(".pdf")
            page=PdfReader(str(path)).pages[0];box=page.mediabox
            width=WIDTH*scale
            factor=width/float(box.width);height=float(box.height)*factor
            y-=height+4;placements.append((path,LEFT+(WIDTH-width)/2,y,factor));y-=6
            item(para(inline(el.find("figcaption")),"Study",8.25*scale,11.0*scale,"#40575e"),after=9)
    return y,placements

def main():
    doc=ET.parse(PAPER/"manuscript.html")
    # The HTML keeps offline paths; a standalone PDF resolves them at the cited evidence commit.
    snapshot=doc.find(".//a[@id='evidence-snapshot']").attrib["href"]
    manuscript_url=snapshot.replace("/tree/","/blob/")+"/paper/manuscript.html"
    for link in doc.findall(".//a[@href]"):
        href=link.attrib["href"]
        if not href.startswith("#"):
            link.set("href",urljoin(manuscript_url,href))
    sections=doc.findall(".//main/section")
    size=next((s for s in [1.0,.99,.98,.97,.96,.95,.94,.93,.92] if min(render(sec,s)[0] for sec in sections)>BOTTOM),None)
    if size is None:raise ValueError([(s.attrib["id"],round(render(s,.92)[0])) for s in sections])
    dest=PAPER/"sequencing_allocation.pdf"
    with BytesIO() as base:
        pdf=Canvas(base,pagesize=letter,invariant=1)
        pdf.setTitle(doc.findtext(".//main/section/h1"))
        pdf.setAuthor("Sequencing allocation study");pdf.setSubject("Donor-held-out sequencing allocation benchmarks")
        vector=[]
        for i,sec in enumerate(sections,1):
            name=sec.attrib["data-running"];pdf.bookmarkPage(sec.attrib["id"]);pdf.addOutlineEntry(name,sec.attrib["id"],level=0)
            pdf.setFillColor(colors.HexColor(TEAL));pdf.setFont("Study-Bold",8.3);pdf.drawString(LEFT,757,"SEQUENCING ALLOCATION")
            pdf.setFont("Study",8.2);pdf.drawRightString(W-LEFT,757,name)
            pdf.setStrokeColor(colors.HexColor("#b8c9c7"));pdf.setLineWidth(.55);pdf.line(LEFT,749,W-LEFT,749)
            y,places=render(sec,size,pdf);vector.append(places)
            assert y>BOTTOM
            pdf.line(LEFT,43,W-LEFT,43);pdf.setFillColor(colors.HexColor("#536970"));pdf.setFont("Study",8)
            pdf.drawString(LEFT,29,"Donor-held-out single-cell benchmarks");pdf.drawRightString(W-LEFT,29,f"{i} / {len(sections)}")
            pdf.showPage()
        pdf.save()
        base.seek(0);out=PdfWriter(clone_from=base)
        for page,figures in zip(out.pages,vector):
            for path,x,y,factor in figures:
                graphic=PdfReader(str(path)).pages[0]
                page.merge_transformed_page(graphic,Transformation().scale(factor).translate(x,y),expand=False)
        with dest.open("wb") as handle:out.write(handle)
    checked=PdfReader(str(dest));assert len(checked.pages)==len(checked.outline)==len(sections)
    print(f"Rendered {len(sections)} pages with {sum(map(len,vector))} embedded vector figures. Text scale {size}",flush=True)

if __name__=="__main__":main()
