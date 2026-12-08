# BI-Bench Source Power BI Files

This folder contains the source Power BI projects (`.pbix`) of the 100 BI-Bench queries in
[`../queries.json`](../queries.json), together with a map from each query to the dashboard visual it was derived from.

## Contents

| Path | Description |
|---|---|
| `<query_id>.pbix` | The Power BI project the query comes from. |
| `query_tab_visual.csv` | The report page and visual that each query was derived from (see below). |

## query_tab_visual.csv

One row per BI-Bench query. Each row points to the dashboard visual, inside that query's Power BI file
(`<query_id>.pbix` in this folder), that the query was derived from.

| Column | Meaning |
|---|---|
| `query_id` | BI-Bench query id. |
| `tab_no` | Report page (tab) holding the source visual, counted from 1 in the order the tabs appear in Power BI Desktop. Hidden pages are counted too. |
| `visual_no_on_page` | Position of the source visual on that page, counted from 1 top-to-bottom, then left-to-right. Every element on the page counts, including slicers, cards, text boxes, images and shapes. |
| `visual_type` | Kind of visual, using Power BI's internal type name, e.g. `tableEx` (table), `pivotTable` (matrix), `clusteredColumnChart`, `lineChart`, `lineClusteredColumnComboChart`. |
