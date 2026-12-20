import io
import runpy
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('values', [[0, 1, 0, 1], list(range(20))])
def test_prediction_charts_and_comparison(monkeypatch, values):
    def csv(items):
        return io.StringIO('prediction\n' + '\n'.join(map(str, items)))

    uploads = iter([csv(values), csv(values[::-1])])
    charts, errors = [], []
    noop = lambda *args, **kwargs: None
    streamlit = SimpleNamespace(
        set_page_config=noop, title=noop, write=noop, metric=noop, dataframe=noop,
        subheader=noop, download_button=noop,
        file_uploader=lambda *args, **kwargs: next(uploads),
        bar_chart=lambda value: charts.append(value),
        line_chart=lambda value: charts.append(value),
        error=lambda value: errors.append(value),
    )
    monkeypatch.setitem(sys.modules, 'streamlit', streamlit)
    runpy.run_path('app.py')
    assert not errors
    assert len(charts) == 3
