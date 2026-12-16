# Luca Santoro, academic website

Source of [lucasantoro97.github.io/cv](https://lucasantoro97.github.io/cv/): publications, projects, talks, articles for a general audience, teaching and curriculum vitae.

The site is built with Hugo `0.136.5` extended and published on GitHub Pages by [the Pages workflow](.github/workflows/publish.yaml) at every push to `main`. The GitHub repository is a mirror: commits go to the primary repository.

```bash
hugo --minify --baseURL "https://lucasantoro97.github.io/cv/"
npx pagefind --site public
```

## Where things are

| To change | Edit |
|---|---|
| Positions, education, qualifications, patents, service, teaching | `data/cv.yaml` |
| Articles for a general audience | `data/writing.yaml` |
| Research areas on the home page | `data/research.yaml` |
| News on the home page | `data/news.yaml` |
| Conference list | `data/conferences.yaml` |
| A publication | `content/publication/<id>/index.md` and its `cite.bib`; add the entry to `static/uploads/santoro-publications.bib` too |
| Home page, English and Italian | `content/_index.md`, `content/it.md` |
| Page templates and style | `layouts/`, `assets/css/site.css` |

Counts of papers are computed from the publication pages. `publications.bib` in the root only feeds the old import workflow and is not read by the site.

## CV as PDF

`static/uploads/resume.pdf` is printed from the CV page, so it must be rendered again after a change to `data/cv.yaml` or to the publications:

```bash
hugo --environment cvpdf --baseURL "https://lucasantoro97.github.io/cv/" -d pdfsite
node tools/render.cjs   # needs playwright-core; writes out/resume.pdf and out/sharing.jpg
cp out/resume.pdf static/uploads/resume.pdf
```
