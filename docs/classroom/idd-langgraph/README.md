# Intelligent Data Detective classroom packet

Download the PowerPoint to edit or present all 14 slides. Every slide has speaker notes with timing, narration, questions, and suggested responses. The LangGraph workflow and demo diagrams use editable PowerPoint shapes and connectors. The four retail charts are embedded as the original PNGs.

- [Editable PowerPoint with speaker notes](IDD-Classroom-Slides.pptx)
- [Interactive slides](IDD-Classroom-Slides.html) and [printable slides](IDD-Classroom-Slides.pdf)
- [Instructor script](IDD-Instructor-Script.html) and [printable instructor script](IDD-Instructor-Script.pdf)
- [Python demo](retail_graph_demo.py), [180 synthetic retail orders](IDD-Retail-Cleaned.csv), and [classroom report PDF](IDD-Retail-Run-Report.pdf)

Download the HTML files and open them in a browser to use the slides offline. Use the arrow keys to advance and press Z to enlarge a chart. Slide 7 previews both demo results. The PowerPoint shows the two outcomes together.

To run the demo from this directory, use an environment with LangGraph installed. The demo uses two invented orders and requires no API key.

```text
python retail_graph_demo.py
python retail_graph_demo.py --mismatch
```

The first command returns PASS with zero mismatches. The second returns REVIEW with one mismatch. The retail data and report are from the saved Dell teaching example. The report's links were verified on an offline copy of the saved outputs. The original workflow's final file check failed, and live CP5 qualification remains open. See [PR #226](https://github.com/dhar174/intelligent_data_detective/pull/226) for the validation record.