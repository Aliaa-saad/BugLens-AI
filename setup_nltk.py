"""Install the two standard NLTK resources used in the preprocessing section."""
import nltk
from nltk.corpus import stopwords, wordnet

if __name__ == "__main__":
    for package, resource in [("stopwords", stopwords), ("wordnet", wordnet)]:
        try:
            resource.ensure_loaded()
        except LookupError:
            if not nltk.download(package, raise_on_error=True):
                raise RuntimeError(f"Could not download NLTK {package}. Check your internet connection.")
        resource.ensure_loaded()
        print(f"Ready: {package}")
