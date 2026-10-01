from streamlit.testing.v1 import AppTest
app = AppTest.from_file('dashboard/app.py', default_timeout=30).run()
assert not app.exception, [x.message for x in app.exception]
assert len(app.metric) >= 4
app.sidebar.text_input[0].set_value('no-such-mention-xyz').run()
assert not app.exception
assert any('No tweets match' in x.value for x in app.info)
app.sidebar.text_input[0].set_value('').run()
app.text_area[0].set_value('This service is not good.')
next(b for b in app.button if b.label == 'Analyze sentiment').click().run()
assert not app.exception
assert any(m.value == 'Negative' for m in app.metric)
assert not any('Course project' in tab.label for tab in app.tabs)
print('App checks passed: full local dataset, empty scope and manual text analysis')

