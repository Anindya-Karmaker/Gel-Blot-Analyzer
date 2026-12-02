#!/usr/bin/env python3
"""Build the in-app User Guide (user_guide.zip) from the Word user guide.

    python build_user_guide.py ["USER_GUIDE_Gel Blot Analyzer v8.docx"] [--version 9.9.2]

The application's Help window (F1 / toolbar "?") reads user_guide.zip: guide.html plus
img/*.png. Re-run this script whenever the .docx is edited, then rebuild the app (both
build specs bundle user_guide.zip next to Icon.png).

Why a dedicated converter and not pandoc / LibreOffice: the guide relies on things those
drop -- picture CROPS (a:srcRect, ~10 screenshots), coloured OUTLINE BOXES drawn over two
screenshots as floating shapes, a GROUP of five screenshots laid out as one figure, coloured
runs, shaded table cells and Word's automatic heading / list numbering. Everything is baked
here: crops and boxes are applied to the PNGs, the group is composed into one PNG, and the
numbering is resolved into real <ol>/<ul> lists and heading numbers. The output is plain
HTML4 + CSS of the subset QTextBrowser renders.
"""
import html
import io
import os
import re
import sys
import zipfile

from lxml import etree
from PIL import Image, ImageDraw

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "wps": "http://schemas.microsoft.com/office/word/2010/wordprocessingShape",
    "wpg": "http://schemas.microsoft.com/office/word/2010/wordprocessingGroup",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}
W = "{%s}" % NS["w"]
EMU_PER_PX = 9525.0          # 96 dpi
TWIP_PER_PX = 15.0           # 1440 twips / 96 px
MAX_DPR = 2.0                # keep at most 2x the displayed size (sharp on HiDPI)


def q(tag):
    p, t = tag.split(":")
    return "{%s}%s" % (NS[p], t)


def local(el):
    return etree.QName(el).localname if isinstance(el.tag, str) else ""


def wval(el, attr="val"):
    if el is None:
        return None
    return el.get(W + attr)


def on(el):
    """Word toggle property (<w:b/>, <w:b w:val="0"/>)."""
    if el is None:
        return None
    v = el.get(W + "val")
    return v not in ("0", "false", "off", "none")


class Guide:
    def __init__(self, docx_path, version=None):
        self.z = zipfile.ZipFile(docx_path)
        self.version = version
        self.doc = etree.fromstring(self.z.read("word/document.xml"))
        self.rels = {}
        rels = etree.fromstring(self.z.read("word/_rels/document.xml.rels"))
        for r in rels:
            self.rels[r.get("Id")] = (r.get("Target"), r.get("TargetMode"))
        self.theme = self._read_theme()
        self.styles = self._read_styles()
        self.numbering = self._read_numbering()
        self.num_counters = {}
        self.num_restarted = {}     # numId -> levels whose startOverride was applied
        self.images = {}            # name -> PNG bytes
        self.img_seq = 0
        self.headings = []          # (level, anchor, text)
        self.h1_count = 0
        self.anchor_seq = 0
        sect = self.doc.find(".//" + W + "sectPr")
        pg = sect.find(W + "pgSz"); mar = sect.find(W + "pgMar")
        self.col_w_emu = (int(wval(pg, "w")) - int(wval(mar, "left")) - int(wval(mar, "right"))) * 635

    # ---------------------------------------------------------------- reading parts
    def _read_theme(self):
        out = {}
        try:
            t = etree.fromstring(self.z.read("word/theme/theme1.xml"))
            cs = t.find(".//" + q("a:clrScheme"))
            for c in cs:
                srgb = c.find(q("a:srgbClr")); sysc = c.find(q("a:sysClr"))
                out[local(c)] = (srgb.get("val") if srgb is not None
                                 else (sysc.get("lastClr") if sysc is not None else "000000"))
        except Exception:
            pass
        out.setdefault("tx1", out.get("dk1", "000000")); out.setdefault("bg1", out.get("lt1", "FFFFFF"))
        return out

    def _read_styles(self):
        st = etree.fromstring(self.z.read("word/styles.xml"))
        styles = {}
        for s in st.findall(W + "style"):
            sid = s.get(W + "styleId")
            rpr = s.find(W + "rPr"); ppr = s.find(W + "pPr")
            styles[sid] = {
                "type": s.get(W + "type"),
                "name": wval(s.find(W + "name")) or sid,
                "based": wval(s.find(W + "basedOn")),
                "rpr": rpr, "ppr": ppr,
            }
        return styles

    def _read_numbering(self):
        try:
            n = etree.fromstring(self.z.read("word/numbering.xml"))
        except KeyError:
            return {}
        abstract = {}
        for a in n.findall(W + "abstractNum"):
            lv = {}
            for l in a.findall(W + "lvl"):
                lv[int(l.get(W + "ilvl"))] = {
                    "fmt": wval(l.find(W + "numFmt")) or "decimal",
                    "text": wval(l.find(W + "lvlText")) or "",
                    "start": int(wval(l.find(W + "start")) or 1),
                }
            abstract[a.get(W + "abstractNumId")] = lv
        nums = {}
        for num in n.findall(W + "num"):
            aid = wval(num.find(W + "abstractNumId"))
            levels = {k: dict(v) for k, v in abstract.get(aid, {}).items()}
            restart = {}
            # <w:lvlOverride><w:startOverride/> restarts the list at that level the first
            # time this w:num is used (Word continues numbering across w:nums that share an
            # abstractNum unless they carry a startOverride).
            for ov in num.findall(W + "lvlOverride"):
                il = int(ov.get(W + "ilvl") or 0)
                so = ov.find(W + "startOverride")
                lvl = ov.find(W + "lvl")
                if lvl is not None:
                    levels[il] = {
                        "fmt": wval(lvl.find(W + "numFmt")) or levels.get(il, {}).get("fmt", "decimal"),
                        "text": wval(lvl.find(W + "lvlText")) or levels.get(il, {}).get("text", ""),
                        "start": int(wval(lvl.find(W + "start")) or levels.get(il, {}).get("start", 1)),
                    }
                if so is not None:
                    restart[il] = int(wval(so) or 1)
            nums[num.get(W + "numId")] = {"abstract": aid, "levels": levels, "restart": restart}
        return nums

    # ---------------------------------------------------------------- style helpers
    def _style_chain(self, sid):
        chain = []
        while sid and sid in self.styles and sid not in chain:
            chain.append(sid)
            sid = self.styles[sid]["based"]
        return chain

    def _style_ppr(self, sid, tag):
        for s in self._style_chain(sid):
            ppr = self.styles[s]["ppr"]
            if ppr is not None and ppr.find(W + tag) is not None:
                return ppr.find(W + tag)
        return None

    def _style_rpr(self, sid, tag):
        for s in self._style_chain(sid):
            rpr = self.styles[s]["rpr"]
            if rpr is not None and rpr.find(W + tag) is not None:
                return rpr.find(W + tag)
        return None

    def _color(self, el):
        """Hex colour of a <w:color>, or None for auto."""
        if el is None:
            return None
        v = el.get(W + "val")
        if not v or v == "auto":
            return None
        return v.upper()

    def _drawing_color(self, parent):
        if parent is None:
            return None
        s = parent.find(q("a:srgbClr"))
        if s is not None:
            return s.get("val")
        s = parent.find(q("a:schemeClr"))
        if s is not None:
            return self.theme.get(s.get("val"), "000000")
        return None

    # ---------------------------------------------------------------- numbering
    def _num_label(self, num_id, ilvl):
        num = self.numbering.get(num_id)
        if not num:
            return None, None
        key = num["abstract"]
        levels = num["levels"]
        counters = self.num_counters.setdefault(key, {})
        lv = levels.get(ilvl, {"fmt": "bullet", "text": "•", "start": 1})
        used = self.num_restarted.setdefault(num_id, set())
        if ilvl in num.get("restart", {}) and ilvl not in used:
            counters[ilvl] = num["restart"][ilvl] - 1     # startOverride: begin again here
        used.add(ilvl)
        counters[ilvl] = counters.get(ilvl, lv["start"] - 1) + 1
        for deeper in [k for k in counters if k > ilvl]:
            del counters[deeper]
        if lv["fmt"] == "bullet":
            return "bullet", None
        txt = lv["text"]

        def fmt(level):
            n = counters.get(level, levels.get(level, {}).get("start", 1))
            f = levels.get(level, {}).get("fmt", "decimal")
            if f == "lowerLetter":
                return chr(ord("a") + (n - 1) % 26)
            if f == "upperLetter":
                return chr(ord("A") + (n - 1) % 26)
            if f in ("lowerRoman", "upperRoman"):
                r = _roman(n)
                return r if f == "upperRoman" else r.lower()
            return str(n)
        label = re.sub(r"%(\d)", lambda m: fmt(int(m.group(1)) - 1), txt)
        return lv["fmt"], (label, counters[ilvl])

    # ---------------------------------------------------------------- images
    def _media(self, rid):
        tgt = self.rels.get(rid, (None, None))[0]
        if not tgt:
            return None
        path = "word/" + tgt if not tgt.startswith("/") else tgt[1:]
        try:
            im = Image.open(io.BytesIO(self.z.read(path)))
            im.load()
            return im
        except Exception:
            return None

    def _crop(self, im, blip_fill):
        src = blip_fill.find(q("a:srcRect")) if blip_fill is not None else None
        if src is None or im is None:
            return im
        w, h = im.size
        f = {k: int(src.get(k, "0")) / 100000.0 for k in ("l", "t", "r", "b")}
        box = (int(round(w * f["l"])), int(round(h * f["t"])),
               int(round(w * (1 - f["r"]))), int(round(h * (1 - f["b"]))))
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            return im
        return im.crop(box)

    def _add_image(self, im, disp_w, disp_h, alt="", border=False):
        """Store `im` (capped at MAX_DPR x its display size) and return its <img> tag.
        `border`: the picture has an outline in the .docx (a thin grey frame) -> draw it in."""
        disp_w = max(1, int(round(disp_w))); disp_h = max(1, int(round(disp_h)))
        if im.mode not in ("RGB", "RGBA", "L", "LA"):
            im = im.convert("RGBA")
        cap_w = int(disp_w * MAX_DPR)
        if im.size[0] > cap_w:
            im = im.resize((cap_w, max(1, int(round(im.size[1] * cap_w / im.size[0])))), Image.LANCZOS)
        if border and disp_w >= 120:
            im = im.convert("RGBA")
            lw = max(1, int(round(im.size[0] / float(disp_w))))
            ImageDraw.Draw(im).rectangle([0, 0, im.size[0] - 1, im.size[1] - 1], outline="#A6A6A6", width=lw)
        self.img_seq += 1
        name = "img/fig%03d.png" % self.img_seq
        buf = io.BytesIO(); im.save(buf, "PNG", optimize=True)
        self.images[name] = buf.getvalue()
        return '<img src="%s" width="%d" height="%d" alt="%s" />' % (
            name, disp_w, disp_h, html.escape(alt, quote=True))

    def _pic_image(self, pic):
        blip_fill = pic.find(q("pic:blipFill"))
        blip = blip_fill.find(q("a:blip")) if blip_fill is not None else None
        if blip is None:
            return None
        im = self._media(blip.get(q("r:embed")))
        return self._crop(im, blip_fill)

    def _compose_group(self, grp, ext_emu):
        """Render a wpg group of pictures into one RGBA image (child coordinate space)."""
        gx = grp.find(q("wpg:grpSpPr") + "/" + q("a:xfrm"))
        ch_off = gx.find(q("a:chOff")); ch_ext = gx.find(q("a:chExt"))
        cx0, cy0 = int(ch_off.get("x")), int(ch_off.get("y"))
        cw, chh = int(ch_ext.get("cx")), int(ch_ext.get("cy"))
        disp_w = ext_emu[0] / EMU_PER_PX
        scale = disp_w * MAX_DPR / cw                 # px per child unit
        canvas = Image.new("RGBA", (max(1, int(cw * scale)), max(1, int(chh * scale))), (255, 255, 255, 0))
        for pic in grp.iter(q("pic:pic")):
            xf = pic.find(q("pic:spPr") + "/" + q("a:xfrm"))
            off = xf.find(q("a:off")); ext = xf.find(q("a:ext"))
            im = self._pic_image(pic)
            if im is None:
                continue
            x = (int(off.get("x")) - cx0) * scale; y = (int(off.get("y")) - cy0) * scale
            w = int(ext.get("cx")) * scale; h = int(ext.get("cy")) * scale
            im = im.convert("RGBA").resize((max(1, int(round(w))), max(1, int(round(h)))), Image.LANCZOS)
            canvas.alpha_composite(im, (int(round(x)), int(round(y))))
        return canvas

    @staticmethod
    def _draw_boxes(im, boxes):
        """Draw outline rectangles (x, y, w, h, line_w, '#rrggbb') given in IMAGE pixels."""
        im = im.convert("RGBA")
        d = ImageDraw.Draw(im)
        for x, y, w, h, lw, col in boxes:
            lw = max(1, int(round(lw)))
            half = lw / 2.0
            d.rectangle([x - half, y - half, x + w + half, y + h + half], outline=col, width=lw)
        return im

    def _drawing(self, drawing, para_info):
        """HTML for one <w:drawing>. Floating outline shapes are queued on para_info."""
        out = []
        for holder in drawing:
            kind = local(holder)                    # inline / anchor
            ext = holder.find(q("wp:extent"))
            ext_emu = (int(ext.get("cx")), int(ext.get("cy")))
            disp = (ext_emu[0] / EMU_PER_PX, ext_emu[1] / EMU_PER_PX)
            gd = holder.find(q("a:graphic") + "/" + q("a:graphicData"))
            if gd is None:
                continue
            docpr = holder.find(q("wp:docPr"))
            alt = (docpr.get("descr") or "") if docpr is not None else ""
            pic = gd.find(q("pic:pic")); grp = gd.find(q("wpg:wgp")); shp = gd.find(q("wps:wsp"))
            if pic is not None:
                im = self._pic_image(pic)
                if im is None:
                    continue
                sppr = pic.find(q("pic:spPr"))
                border = sppr is not None and sppr.find(q("a:ln")) is not None
                entry = {"im": im, "disp": disp, "ext": ext_emu, "alt": alt, "kind": kind, "border": border}
                para_info["pics"].append(entry)
                out.append(("pic", entry))
            elif grp is not None:
                im = self._compose_group(grp, ext_emu)
                entry = {"im": im, "disp": disp, "ext": ext_emu, "alt": alt, "kind": kind}
                para_info["pics"].append(entry)
                out.append(("pic", entry))
            elif shp is not None and kind == "anchor":
                sppr = shp.find(q("wps:spPr"))
                ln = sppr.find(q("a:ln")) if sppr is not None else None
                col = None; lw = 12700
                if ln is not None:
                    lw = int(ln.get("w", "12700"))
                    col = self._drawing_color(ln.find(q("a:solidFill")))
                if col is None:   # style-referenced line colour
                    lnref = shp.find(q("wps:style") + "/" + q("a:lnRef"))
                    col = self._drawing_color(lnref) if lnref is not None else "000000"
                ph = holder.find(q("wp:positionH")); pv = holder.find(q("wp:positionV"))

                def _off(pos):
                    o = pos.find(q("wp:posOffset")) if pos is not None else None
                    return int(o.text) if o is not None else 0
                para_info["boxes"].append({
                    "x": _off(ph), "y": _off(pv),
                    "relH": ph.get("relativeFrom") if ph is not None else "column",
                    "relV": pv.get("relativeFrom") if pv is not None else "paragraph",
                    "w": ext_emu[0], "h": ext_emu[1], "lw": lw, "col": "#" + col,
                })
        return out

    def _finish_pictures(self, para_info, jc, ind_left_emu):
        """Bake queued outline boxes into the paragraph's inline picture, emit <img> tags."""
        tags = {}
        target = next((p for p in para_info["pics"] if p["kind"] == "inline"), None)
        if target is not None and para_info["boxes"]:
            img_w_emu = target["ext"][0]
            avail = self.col_w_emu - ind_left_emu
            img_x = ind_left_emu + ((avail - img_w_emu) / 2.0 if jc == "center"
                                    else (avail - img_w_emu if jc == "right" else 0))
            img_y = 0
            im = target["im"]
            sx = im.size[0] / float(target["ext"][0]); sy = im.size[1] / float(target["ext"][1])
            boxes = []
            for b in para_info["boxes"]:
                boxes.append(((b["x"] - img_x) * sx, (b["y"] - img_y) * sy,
                              b["w"] * sx, b["h"] * sy, b["lw"] * sx, b["col"]))
            target["im"] = self._draw_boxes(im, boxes)
        for p in para_info["pics"]:
            tags[id(p)] = self._add_image(p["im"], p["disp"][0], p["disp"][1], p["alt"],
                                          border=p.get("border", False))
        return tags

    # ---------------------------------------------------------------- runs
    def _run_css(self, rpr, pstyle):
        css = []; wrap_open = ""; wrap_close = ""
        rstyle = wval(rpr.find(W + "rStyle")) if rpr is not None else None

        def prop(tag):
            el = rpr.find(W + tag) if rpr is not None else None
            if el is not None:
                return el
            if rstyle:
                el = self._style_rpr(rstyle, tag)
                if el is not None:
                    return el
            return None
        b = on(prop("b")); i = on(prop("i")); u = prop("u"); strike = on(prop("strike"))
        if b:
            wrap_open += "<b>"; wrap_close = "</b>" + wrap_close
        if b is False and pstyle and on(self._style_rpr(pstyle, "b")):
            css.append("font-weight:normal")
        if i:
            wrap_open += "<i>"; wrap_close = "</i>" + wrap_close
        if u is not None and wval(u) not in (None, "none"):
            css.append("text-decoration:underline")
        if strike:
            css.append("text-decoration:line-through")
        col = self._color(prop("color"))
        if col and col not in ("000000", "1A1C1E", "1F2328", "FFFFFF"):
            css.append("color:#%s" % col)
        hl = wval(prop("highlight"))
        if hl and hl != "none":
            css.append("background-color:%s" % _HIGHLIGHT.get(hl, hl))
        shd = prop("shd")
        if shd is not None and (shd.get(W + "fill") or "auto") not in ("auto", "FFFFFF"):
            css.append("background-color:#%s" % shd.get(W + "fill"))
        va = wval(prop("vertAlign"))
        if va == "superscript":
            wrap_open += "<sup>"; wrap_close = "</sup>" + wrap_close
        elif va == "subscript":
            wrap_open += "<sub>"; wrap_close = "</sub>" + wrap_close
        fonts = prop("rFonts")
        fam = fonts.get(W + "ascii") if fonts is not None else None
        if (fam and re.search(r"Courier|Consolas|Mono|Menlo", fam)) or rstyle in ("HTMLCode", "inline-code"):
            css.append("font-family:'Menlo','Consolas','Courier New',monospace")
        sz = wval(prop("sz"))
        if sz and rstyle != "HTMLCode":
            base = wval(self._style_rpr(pstyle, "sz")) if pstyle else None
            base = int(base) if base else 24
            if int(sz) != base:
                css.append("font-size:%.1fpt" % (int(sz) / 2.0 * 0.95))
        if css:
            wrap_open = '<span style="%s">' % ";".join(css) + wrap_open
            wrap_close = wrap_close + "</span>"
        return wrap_open, wrap_close

    def _inline(self, parent, pstyle, para_info, state):
        """HTML for the inline content (runs, links, fields, drawings) of `parent`."""
        out = []
        for el in parent:
            tag = local(el)
            if tag == "r":
                out.append(self._run(el, pstyle, para_info, state))
            elif tag == "hyperlink":
                rid = el.get(q("r:id")); anchor = el.get(W + "anchor")
                href = None
                if rid and rid in self.rels:
                    href = self.rels[rid][0]
                elif anchor:
                    href = "#" + anchor
                inner = self._inline(el, pstyle, para_info, state)
                if para_info.get("toc"):
                    inner = re.sub(r"(\s|&#160;|\t)*\d+\s*$", "", inner)
                out.append('<a href="%s">%s</a>' % (html.escape(href or "#", quote=True), inner)
                           if href else inner)
            elif tag in ("smartTag", "ins", "customXml", "sdt", "sdtContent", "fldSimple"):
                out.append(self._inline(el.find(W + "sdtContent") if tag == "sdt" else el,
                                        pstyle, para_info, state))
            elif tag == "bookmarkStart":
                name = el.get(W + "name")
                if name and not name.startswith("_GoBack"):
                    out.append('<a name="%s"></a>' % html.escape(name, quote=True))
                    para_info["bookmarks"].append(name)
            elif tag == "AlternateContent":
                choice = el.find(q("mc:Choice"))
                if choice is not None:
                    out.append(self._inline(choice, pstyle, para_info, state))
        return "".join(out)

    def _run(self, r, pstyle, para_info, state):
        rpr = r.find(W + "rPr")
        parts = []
        for el in r:
            tag = local(el)
            if tag == "fldChar":
                t = el.get(W + "fldCharType")
                if t == "begin":
                    state["fld"].append("instr")
                elif t == "separate" and state["fld"]:
                    state["fld"][-1] = "result"
                elif t == "end" and state["fld"]:
                    state["fld"].pop()
                continue
            if tag == "instrText":
                continue
            if state["fld"] and state["fld"][-1] == "instr":
                continue
            if tag == "t":
                parts.append(html.escape(el.text or ""))
            elif tag == "tab":
                parts.append(" " if para_info.get("toc") else "&#160;&#160;&#160;&#160;")
            elif tag == "br":
                if el.get(W + "type") != "page":
                    parts.append("<br />")
            elif tag in ("noBreakHyphen", "softHyphen"):
                parts.append("-" if tag == "noBreakHyphen" else "")
            elif tag == "sym":
                parts.append(_SYM.get((el.get(W + "char") or "").upper(), ""))
            elif tag == "drawing":
                for kind, entry in self._drawing(el, para_info):
                    parts.append("\x00PIC%d\x00" % id(entry))
            elif tag == "AlternateContent":
                choice = el.find(q("mc:Choice"))
                if choice is not None:
                    for d in choice.iter(W + "drawing"):
                        for kind, entry in self._drawing(d, para_info):
                            parts.append("\x00PIC%d\x00" % id(entry))
        text = "".join(parts)
        if not text:
            return ""
        if "\x00PIC" in text:
            return text
        o, c = self._run_css(rpr, pstyle)
        return o + text + c

    # ---------------------------------------------------------------- paragraphs
    def paragraph(self, p, in_table=False):
        ppr = p.find(W + "pPr")
        sid = wval(ppr.find(W + "pStyle")) if ppr is not None else None
        sid = sid or "Normal"
        sname = self.styles.get(sid, {}).get("name", sid)

        def pp(tag):
            el = ppr.find(W + tag) if ppr is not None else None
            return el if el is not None else self._style_ppr(sid, tag)
        jc = wval(pp("jc")) or "left"
        ind = pp("ind")
        ind_left = int((ind.get(W + "left") or ind.get(W + "start") or 0)) if ind is not None else 0
        hanging = int(ind.get(W + "hanging") or 0) if ind is not None else 0
        first = int(ind.get(W + "firstLine") or 0) if ind is not None else 0
        sp = pp("spacing")
        before = int(sp.get(W + "before") or 0) if sp is not None else 0
        after = int(sp.get(W + "after") or 0) if sp is not None else 0
        numpr = ppr.find(W + "numPr") if ppr is not None else None
        if numpr is None:
            numpr = self._style_ppr(sid, "numPr")
        num_id = ilvl = None
        if numpr is not None:
            num_id = wval(numpr.find(W + "numId"))
            ilvl = int(wval(numpr.find(W + "ilvl")) or 0)
            if num_id == "0":
                num_id = None
        outline = wval(pp("outlineLvl"))
        if sid == "TOCHeading" or (sid in ("TOC1", "TOC2") and ppr is not None and ppr.find(W + "tabs") is not None):
            return ("block", "")   # printed contents list: the Help window has its own contents panel
        para_info = {"pics": [], "boxes": [], "bookmarks": [], "toc": sid.upper().startswith("TOC")}
        state = {"fld": []}
        body = self._inline(p, sid, para_info, state)
        tags = self._finish_pictures(para_info, jc, ind_left * 635)
        for k, v in tags.items():
            body = body.replace("\x00PIC%d\x00" % k, v)
        text_only = re.sub(r"<[^>]+>", "", body).replace("&#160;", " ").strip()

        heading_level = None
        if sname.lower().startswith("heading") or outline is not None:
            try:
                heading_level = int(outline) + 1 if outline is not None else int(sname.split()[-1])
            except ValueError:
                heading_level = None
        if (heading_level is None and not in_table and num_id is None
                and re.match(r"^\d+\.\d+\.?\s+[A-Z]", text_only) and len(text_only) < 90
                and re.match(r"^(<a [^>]*></a>)*<b>", body.strip())):
            heading_level = 2      # a numbered section title typed in Normal style ("3.1 ...")
        if sid == "Title" and self.version:
            body = re.sub(r"v\d+(\.\d+)+", "v" + self.version, body)

        list_info = None
        if num_id and heading_level is None:
            fmt, lab = self._num_label(num_id, ilvl)
            if fmt:
                list_info = (num_id, ilvl, fmt, lab)
        elif num_id and heading_level:
            fmt, lab = self._num_label(num_id, ilvl)
            if lab and text_only:
                body = html.escape(lab[0].rstrip(".")) + ". " + body if not re.match(r"^\d", text_only) else body

        if heading_level and text_only:
            self.anchor_seq += 1
            anchor = "sec%d" % self.anchor_seq
            label = re.sub(r"<[^>]+>", "", body)
            label = html.unescape(label).replace("\xa0", " ").strip()
            self.headings.append((heading_level, anchor, label))
            lvl = min(heading_level, 4)
            return ("block", '<h%d><a name="%s"></a>%s</h%d>' % (lvl, anchor, body, lvl))

        if not text_only and "<img" not in body:
            if in_table:
                return ("block", "")
            return ("block", '<p class="gap">&#160;</p>') if sid not in ("TOC1", "TOC2") else ("block", "")

        css = []
        if jc in ("center", "right"):
            css.append("text-align:%s" % jc)
        elif jc == "both" and "<img" not in body:
            css.append("text-align:justify")
        if not in_table and list_info is None:
            left_px = max(0, (ind_left - hanging) / TWIP_PER_PX) if hanging else ind_left / TWIP_PER_PX
            if "<img" in body and jc == "center":
                left_px = 0
            if left_px:
                css.append("margin-left:%dpx" % round(left_px))
            if first:
                css.append("text-indent:%dpx" % round(first / TWIP_PER_PX))
        css.append("margin-top:%dpx" % round(min(before, 360) / TWIP_PER_PX))
        css.append("margin-bottom:%dpx" % round(max(4 if not in_table else 0, min(after, 360) / TWIP_PER_PX)))
        cls = {"Title": "title", "Subtitle": "subtitle", "TOC1": "toc", "TOC2": "toc2"}.get(sid, "")
        tag = '<p%s style="%s">%s</p>' % (' class="%s"' % cls if cls else "", ";".join(css), body)
        if list_info:
            return ("list", list_info, "<li>%s</li>" % body)
        return ("block", tag)

    # ---------------------------------------------------------------- tables
    def table(self, tbl):
        rows = tbl.findall(W + "tr")
        grid = []           # per row: list of dict(cell, span, vmerge)
        for tr in rows:
            cells = []
            for tc in tr.findall(W + "tc"):
                tcpr = tc.find(W + "tcPr")
                span = int(wval(tcpr.find(W + "gridSpan")) or 1) if tcpr is not None else 1
                vm = tcpr.find(W + "vMerge") if tcpr is not None else None
                vmerge = None if vm is None else (vm.get(W + "val") or "continue")
                shd = tcpr.find(W + "shd") if tcpr is not None else None
                fill = shd.get(W + "fill") if shd is not None else None
                tcw = tcpr.find(W + "tcW") if tcpr is not None else None
                width = None
                if tcw is not None and tcw.get(W + "type") == "dxa":
                    width = int(tcw.get(W + "w") or 0) / TWIP_PER_PX
                cells.append({"tc": tc, "span": span, "vmerge": vmerge, "fill": fill, "w": width,
                              "header": tr.find(W + "trPr") is not None and
                              tr.find(W + "trPr").find(W + "tblHeader") is not None})
            grid.append(cells)
        # rowspans for vertical merges
        def col_index(row, ci):
            return sum(c["span"] for c in grid[row][:ci])
        for ri, cells in enumerate(grid):
            for ci, c in enumerate(cells):
                c["rowspan"] = 1
                if c["vmerge"] == "restart":
                    col = col_index(ri, ci)
                    for rj in range(ri + 1, len(grid)):
                        hit = [d for k, d in enumerate(grid[rj]) if col_index(rj, k) == col]
                        if hit and hit[0]["vmerge"] == "continue":
                            c["rowspan"] += 1
                        else:
                            break
        out = ['<table class="grid" border="1" cellspacing="0" cellpadding="5" width="100%">']
        for cells in grid:
            out.append("<tr>")
            for c in cells:
                if c["vmerge"] == "continue":
                    continue
                inner = self.blocks(c["tc"], in_table=True)
                attrs = []
                if c["span"] > 1:
                    attrs.append('colspan="%d"' % c["span"])
                if c["rowspan"] > 1:
                    attrs.append('rowspan="%d"' % c["rowspan"])
                fill = c["fill"]
                if c["header"] and (not fill or fill == "auto"):
                    fill = "E8EEF7"
                if fill and fill != "auto":
                    attrs.append('bgcolor="#%s"' % fill)
                tagname = "th" if c["header"] else "td"
                out.append("<%s %s>%s</%s>" % (tagname, " ".join(attrs), inner, tagname))
            out.append("</tr>")
        out.append("</table>")
        return "".join(out)

    # ---------------------------------------------------------------- body
    def blocks(self, container, in_table=False):
        out = []
        stack = []          # open lists: (num_id, ilvl, close_tag)

        def close_to(level):
            while stack and stack[-1][1] > level:
                out.append(stack.pop()[2])

        def close_all():
            while stack:
                out.append(stack.pop()[2])

        def handle(el):
            tag = local(el)
            if tag == "p":
                res = self.paragraph(el, in_table)
                if res[0] == "list":
                    _, (num_id, ilvl, fmt, lab), li = res
                    close_to(ilvl)
                    if stack and stack[-1][1] == ilvl and stack[-1][0] != (num_id, fmt):
                        out.append(stack.pop()[2])
                    if not stack or stack[-1][1] < ilvl:
                        if fmt == "bullet":
                            style = ["disc", "circle", "square"][min(ilvl, 2)]
                            out.append('<ul style="list-style-type:%s">' % style); close = "</ul>"
                        else:
                            lst = {"lowerLetter": "lower-alpha", "upperLetter": "upper-alpha",
                                   "lowerRoman": "lower-roman", "upperRoman": "upper-roman"}.get(fmt, "decimal")
                            start = lab[1] if lab else 1
                            out.append('<ol style="list-style-type:%s" start="%d">' % (lst, start)); close = "</ol>"
                        stack.append(((num_id, fmt), ilvl, close))
                    out.append(li)
                else:
                    if res[1] == '<p class="gap">&#160;</p>' and stack:
                        return          # blank line inside a list: keep the list going
                    close_all()
                    out.append(res[1])
            elif tag == "tbl":
                close_all()
                out.append(self.table(el))
            elif tag == "sdt":
                content = el.find(W + "sdtContent")
                if content is not None:
                    for c in content:
                        handle(c)
            elif tag == "AlternateContent":
                choice = el.find(q("mc:Choice"))
                if choice is not None:
                    for c in choice:
                        handle(c)
        for el in container:
            handle(el)
        close_all()
        html_out = "".join(out)
        # collapse runs of blank-line paragraphs (Word uses them for page layout)
        html_out = re.sub(r'(<p class="gap">&#160;</p>){2,}', '<p class="gap">&#160;</p>', html_out)
        return html_out

    def build(self):
        body = self.blocks(self.doc.find(W + "body"))
        title = "Gel Blot Analyzer %sUser Guide" % (("v%s " % self.version) if self.version else "")
        doc = ("<html><head><meta charset=\"utf-8\" /><title>%s</title><style>%s</style></head>"
               "<body>%s</body></html>") % (html.escape(title), CSS, body)
        # turn the TOC's Word bookmark targets into our section anchors where possible
        toc_map = {}
        return doc


def _roman(n):
    vals = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
            (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s; n -= v
    return out


_HIGHLIGHT = {"yellow": "#FFFF00", "green": "#00FF00", "cyan": "#00FFFF", "magenta": "#FF00FF",
              "blue": "#0000FF", "red": "#FF0000", "darkBlue": "#000080", "darkCyan": "#008080",
              "darkGreen": "#008000", "darkMagenta": "#800080", "darkRed": "#800000",
              "darkYellow": "#808000", "darkGray": "#808080", "lightGray": "#C0C0C0", "black": "#000000"}
_SYM = {"F0E0": "→", "F0E8": "→", "F0B7": "•", "F0FC": "✓", "F0D8": "▶",
        "F0A7": "▪", "F0AE": "→"}

# QTextBrowser understands a subset of CSS 2.1; keep to properties it honours.
CSS = """
body { font-family: Arial, Helvetica, sans-serif; font-size: 12pt; color: #1A1C1E; }
h1 { font-family: Arial, Helvetica, sans-serif; font-size: 19pt; font-weight: bold;
     color: #1F3864; margin-top: 26px; margin-bottom: 10px; }
h2 { font-family: Arial, Helvetica, sans-serif; font-size: 14.5pt; font-weight: bold;
     color: #1F3864; margin-top: 18px; margin-bottom: 8px; }
h3 { font-family: Arial, Helvetica, sans-serif; font-size: 13pt; font-weight: bold; }
p.title { font-family: Arial, Helvetica, sans-serif; font-size: 30pt; font-weight: bold;
          text-align: center; margin-top: 30px; }
p.subtitle { font-family: Arial, Helvetica, sans-serif; font-size: 14pt; text-align: center; }
p.toc { font-family: Arial, Helvetica, sans-serif; font-size: 12.5pt; margin-left: 48px;
        margin-top: 2px; margin-bottom: 2px; }
p.toc2 { font-family: Arial, Helvetica, sans-serif; font-size: 11.5pt; margin-left: 76px;
         margin-top: 0px; margin-bottom: 0px; }
p.gap { font-size: 6pt; margin-top: 0px; margin-bottom: 0px; }
li { margin-top: 2px; margin-bottom: 4px; }
a { color: #0563C1; }
table.grid { border-color: #BFBFBF; border-style: solid; margin-top: 6px; margin-bottom: 10px; }
th { font-family: Arial, Helvetica, sans-serif; font-weight: bold; text-align: left; }
td, th { font-size: 11.5pt; vertical-align: top; }
"""


def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    args = [a for a in argv[1:] if not a.startswith("--")]
    version = None
    if "--version" in argv:
        version = argv[argv.index("--version") + 1]
        args = [a for a in args if a != version]
    if version is None:
        try:
            src = open(os.path.join(here, "Gel_blot_analyzer.py"), encoding="utf-8").read()
            version = re.search(r'^APP_VERSION\s*=\s*["\']([^"\']+)', src, re.M).group(1)
        except Exception:
            version = None
    docx_path = args[0] if args else os.path.join(here, "USER_GUIDE_Gel Blot Analyzer v8.docx")
    out_path = args[1] if len(args) > 1 else os.path.join(here, "user_guide.zip")
    g = Guide(docx_path, version)
    page = g.build()
    tmp = out_path + ".tmp"
    with zipfile.ZipFile(tmp, "w") as z:
        z.writestr("guide.html", page.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        for name, data in g.images.items():
            z.writestr(name, data, compress_type=zipfile.ZIP_STORED)
    os.replace(tmp, out_path)
    print("wrote %s: %d images, %d headings, %.1f MB" % (
        out_path, len(g.images), len(g.headings), os.path.getsize(out_path) / 1e6))


if __name__ == "__main__":
    main(sys.argv)
