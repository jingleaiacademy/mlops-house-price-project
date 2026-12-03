"""Phase 6 - Model Development: show the code, prove it works on 5 tiny rows."""
import inspect, pandas as pd
import model
from common import banner

banner(6, "Model Development")
print(inspect.getsource(model.build_model))
tiny = pd.DataFrame({"size_sqft": [1500, 1900, 2200, 2600, 1200], "bedrooms": [2, 3, 4, 5, 2],
                     "age_years": [15, 8, 5, 2, 30]})
price = 200 * tiny.size_sqft + 15000 * tiny.bedrooms - 1000 * tiny.age_years + 50000
m = model.build_model().fit(tiny, price)
print("unit test on 5 rows -> learned $ per sq ft:", round(m.coef_[0]), "(expected 200)")
assert abs(m.coef_[0] - 200) < 1, "model code is broken"
print("PASS: the code learns correctly. Commit it to Git, open a pull request.")
