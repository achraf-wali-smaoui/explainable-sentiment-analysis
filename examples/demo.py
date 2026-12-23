from sentiment import NaiveBayes

data = [("good helpful service", 1), ("good fast delivery", 1),
        ("bad slow service", 0), ("bad damaged delivery", 0)]
model = NaiveBayes().fit(data)
phrase = "good helpful delivery"
prior, words = model.explain(phrase)
print("probability", round(model.probability(phrase), 4), "prior", round(prior, 4))
print("word contributions", {k: round(v, 4) for k, v in words.items()})
