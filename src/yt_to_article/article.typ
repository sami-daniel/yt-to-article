// Bundled, so that building the PDF needs no network. Source: typst.app/universe/package/cmarker
#import "cmarker/lib.typ" as cmarker

#let doc = json("article.json")
#let ui = json("labels.json").at(doc.lang)
#let ink = rgb("#1f2328")
#let soft = rgb("#5b6470")
#let accent = rgb("#8a3324")
#let rule = rgb("#d9d4cc")

// Literata draws Greek capitals with breathing marks over the preceding space, so Greek comes from
// Noto Serif.
#let greek = regex("[\u{0370}-\u{03FF}\u{1F00}-\u{1FFF}]")
#let hebrew = regex("[\u{0590}-\u{05FF}\u{FB1D}-\u{FB4F}]")


#set document(title: doc.title, author: doc.channel)

#set page(
  paper: "a4",
  margin: (x: 3.4cm, top: 2.6cm, bottom: 2.6cm),
  header: context if counter(page).get().first() > 1 {
    set text(8.5pt, fill: soft)
    doc.title
  },
  footer: context {
    set align(center)
    set text(8.5pt, fill: soft)
    counter(page).display("1 / 1", both: true)
  },
)

#set text(
  font: (
    (name: "Noto Serif Hebrew", covers: hebrew),
    (name: "Noto Serif", covers: greek),
    "Literata",
    "Libertinus Serif",
    // macOS families, named because automatic fallback can pick LastResort, which draws a box for
    // every character.
    "Al Nile",
    "Songti SC",
    "Hiragino Mincho ProN",
    "AppleMyungjo",
    "Kohinoor Devanagari",
    "Noto Sans Syriac",
    "Noto Sans Coptic",
    "Apple Symbols",
    "Apple Color Emoji",
  ),
  size: 10.5pt,
  fill: ink,
  lang: doc.lang,
  region: doc.region,
  hyphenate: true,
  costs: (hyphenation: 150%, runt: 200%, widow: 300%, orphan: 300%),
)

#set par(
  justify: true,
  leading: 0.82em,
  spacing: 1.25em,
  justification-limits: (
    spacing: (min: 80%, max: 135%),
    tracking: (min: -0.01em, max: 0.015em),
  ),
)

// Foreign-script runs must not be hyphenated with the patterns of the article language.
#show regex("[\u{0370}-\u{03FF}\u{1F00}-\u{1FFF}]+"): set text(hyphenate: false)
#show regex("[\u{0590}-\u{05FF}\u{FB1D}-\u{FB4F}]+"): set text(
  lang: "he",
  hyphenate: false,
  size: 1.08em,
)

#show heading: set par(justify: false, leading: 0.55em)
#show heading: set text(hyphenate: false)
#show heading: set strong(delta: 0)

#show heading.where(level: 1): it => block(
  above: 2.4em,
  below: 1em,
  sticky: true,
  text(15pt, weight: 650, it.body),
)

#show heading.where(level: 2): it => block(
  above: 1.8em,
  below: 0.95em,
  sticky: true,
  text(12pt, weight: 650, it.body),
)

#show heading.where(level: 3): it => block(
  above: 1.5em,
  below: 0.9em,
  sticky: true,
  text(10.5pt, weight: 650, style: "italic", it.body),
)

#show link: set text(fill: accent)
#show link: it => {
  if type(it.dest) == str and it.dest.contains("?t=") {
    text(0.82em, number-type: "lining", it)
  } else {
    it
  }
}

// Straight quotes become the ones of the article language.
#show "\"": smartquote()
#show "'": smartquote(double: false)

#show raw: set text(font: "DejaVu Sans Mono", size: 0.86em)
#show raw: set smartquote(enabled: false)
#show raw.where(block: true): block.with(
  fill: luma(246),
  inset: 9pt,
  radius: 3pt,
  width: 100%,
)

#show quote.where(block: true): it => block(
  above: 1.8em,
  below: 1.8em,
  breakable: false,
  inset: (left: 1.3em, right: 1em),
  stroke: (left: 2pt + accent),
  {
    set text(13pt, style: "italic", hyphenate: false)
    set par(justify: false, leading: 0.7em)
    it.body
  },
)

#show figure: set block(above: 1.8em, below: 1.8em)
#set figure(placement: auto)
#set place(clearance: 1.8em)
#show figure.caption: it => {
  set text(8.8pt, fill: soft)
  set par(justify: false, leading: 0.6em)
  it
}

#set list(marker: text(fill: accent, sym.bullet), indent: 0.4em, spacing: 0.95em)
#set enum(indent: 0.4em, spacing: 0.95em)
#show list: set block(above: 1.2em, below: 1.4em)
#show enum: set block(above: 1.2em, below: 1.4em)

#set table(
  align: left + top,
  inset: (x: 6pt, y: 6.5pt),
  stroke: (_, y) => (
    top: if y == 0 { 0.9pt + ink } else if y == 1 { 0.5pt + ink } else { 0.4pt + rule },
    bottom: 0.4pt + rule,
  ),
)
#show table: set par(justify: false, leading: 0.6em)
#show table: set text(9.2pt, hyphenate: false)
#show table.cell.where(y: 0): strong

// A text that the video showed: the original, and its translation when there is one.
#let passage(shown, md) = block(
  above: 1.8em,
  below: 1.8em,
  width: 100%,
  inset: (left: 1.3em, right: 1em),
  stroke: (left: 2pt + accent),
  {
    set par(justify: false, leading: 0.7em)
    let translated = shown.translation != ""
    block({
      set text(dir: if shown.rtl { rtl } else { ltr }, hyphenate: false)
      set text(9pt, fill: soft) if translated and shown.text.len() > 300
      shown.text
      if not translated { h(0.4em); md(shown.time) }
    })
    if translated {
      block(above: 1em, { emph(shown.translation); h(0.4em); md(shown.time) })
    }
  },
)

// The model writes the Markdown, so nothing in it may run code, open a file or break the build.
#let md(source) = cmarker.render(
  source,
  raw-typst: false,
  smart-punctuation: false,
  heading-labels: none,
  scope: (
    // The section title is level 1, so anything inside a section is 2 or 3.
    heading: (level: 1, body) => heading(level: calc.clamp(level, 2, 3), body),
    link: (target, body) => {
      if type(target) != str or target == "" {
        body
      } else if target.starts-with("#section-") {
        link(label(target.slice(1)), body)
      } else {
        link(target, body)
      }
    },
    ref: (..) => none,
    image: (name, ..) => {
      if name in doc.figures {
        let shown = doc.figures.at(name)
        figure(
          image(name, width: calc.min(1, shown.ratio * 0.75) * 100%, alt: shown.caption),
          caption: { md(shown.caption); h(0.4em); md(shown.time) },
        )
      } else if name in doc.quotes {
        passage(doc.quotes.at(name), md)
      }
    },
    divider: () => align(center, text(fill: soft, tracking: 0.6em)[\* \* \*]),
  ),
)

#{
  set par(justify: false, leading: 0.5em)
  set text(hyphenate: false)
  show title: set block(above: 0pt, below: 20pt)
  show title: set text(25pt, weight: 700)

  title()
  if doc.subtitle != "" {
    block(above: 0pt, below: 14pt, text(13pt, fill: soft, doc.subtitle))
  }
}

#block(above: 0pt, below: 2em, {
  set text(9pt, fill: soft)
  doc.channel
  h(0.7em); sym.dot.c; h(0.7em)
  doc.duration
  h(0.7em); sym.dot.c; h(0.7em)
  link(doc.url, ui.watch)
})

#block(width: 100%, stroke: (y: 0.6pt + rule), inset: (y: 1.1em), below: 2em, {
  text(9pt, weight: 650, fill: accent, tracking: 0.06em, upper(ui.abstract))
  parbreak()
  md(doc.abstract)
})

#{
  show outline.entry: set par(justify: false)
  show link: set text(fill: ink)
  set strong(delta: 0)
  show outline.entry: set text(9.8pt)
  set outline.entry(fill: repeat(text(fill: rule)[.], gap: 0.25em))

  text(9pt, weight: 650, fill: accent, tracking: 0.06em, upper(ui.contents))
  v(0.3em)
  outline(title: none, depth: 2, indent: 1.2em)
}

#for (i, s) in doc.sections.enumerate(start: 1) {
  [#heading(level: 1, [#i. #md(s.title)]) #label("section-" + str(i))]
  md(s.body)
  if s.readings.len() > 0 {
    let look = (width: 100%, fill: luma(246), inset: 12pt, radius: 3pt, breakable: false)
    block(..look, above: 1.8em, below: 1.8em, {
      text(9pt, weight: 650, fill: soft, tracking: 0.06em, upper(ui.reading))
      parbreak()
      text(8.8pt, fill: soft, ui.reading_note)
      for reading in s.readings { parbreak(); md(reading) }
    })
  }
}

#if doc.glossary.len() > 0 {
  heading(level: 1, ui.glossary)

  let cell(g) = (
    { strong(g.term); if g.original != "" { linebreak(); text(1.12em, g.original) } },
    { md(g.definition); if g.added [ \*]; h(0.4em); md(g.time) },
  )
  table(
    columns: (0.32fr, 0.68fr),
    table.header(ui.term, ui.definition),
    ..doc.glossary.map(cell).flatten(),
  )

  set text(8.8pt, fill: soft)
  if doc.glossary.any(g => g.added) [\* #ui.added]
  if doc.glossary.any(g => g.original != "") { parbreak(); ui.script }
}
