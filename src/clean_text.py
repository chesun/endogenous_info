""" module to pre-process text data"""
import string
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet as wn
from nltk.tokenize import sent_tokenize, word_tokenize
from spellchecker import SpellChecker
import pandas as pd
import contractions
nltk.download('punkt_tab')
nltk.download("stopwords")

__all__ = ["clean_text"]


def _expand_contractions(text: str) -> str:
    """Expand contractions in input text"""
    return contractions.fix(text)


def _tokenize_text(text: str) -> list[list[str]]:
    """
    Tokenize input text

    Args:
        text (str): input text
    Returns:
        list of sentences, each a list of strings
    """
    sents = sent_tokenize(text)
    return [word_tokenize(sent) for sent in sents]


def _flatten(nested: list[list[str]]) -> list[str]:
    """Function to flatten nested list of tokens"""
    return [t for sent in nested for t in sent]


def _correct_spelling(tokens: list[str]) -> list[str]:
    """Function to correct spelling"""
    spell = SpellChecker()
    out = []
    unknown = set(spell.unknown(tokens))
    for t in tokens:
        if not isinstance(t, str) or not t.isalpha():
            out.append(t)
        if t in unknown:
            correct_token = spell.correction(t)
            out.append(correct_token if correct_token else t)
        else:
            out.append(t)
    return out


def _tag_to_pos(tag: str):
    """Map first letter in Penn tag to wordnet POS"""
    posmap = {"J": wn.ADJ, "V": wn.VERB, "N": wn.NOUN, "R": wn.ADV}
    return posmap.get(tag[0], wn.NOUN)


def _lemmatize_text(tokens: list[str]) -> list[str]:
    """Function to lemmatize tokens"""
    _lemmatizer = WordNetLemmatizer()
    tagged = nltk.pos_tag(tokens)
    return [_lemmatizer.lemmatize(token, _tag_to_pos(pos)) for token, pos in tagged]


def _remove_punct(tokens: list[str]) -> list[str]:
    """Remove punctuations from text"""
    # punctuations to remove
    punct = string.punctuation
    out = []
    for t in tokens:
        s = t.translate(str.maketrans("", "", punct))
        # only append non-empty strings
        if s.strip():
            out.append(s)
    return out


def _remove_words(tokens: list[str], words_to_remove: set[str]) -> list[str]:
    """
    Function to remove frequent or rare words or stopwords

    Args: 
      text (str): text string input to remove frequent words from
      words_to_remove (set): set of words to be removed
    Returns:
      modified text string with words removed"""
    return [t for t in tokens if t not in words_to_remove]


def clean_text(
        dataset: pd.DataFrame,
        column: str,
        new_column: str,
        *,
        n_freq: int = 5,
        n_rare: int = 5,
        copy: bool = True
) -> pd.DataFrame:
    """ 
    Pre-processes text data

    Args:
      dataset(pandas dataframe): input dataset including text to process
      column (str): column name
      new_column (str): output column name containing cleaned text
      n_freq (int): how many top most frequent words to remove
      n_rare (int): how many most rare words to remove
      copy (bool): default to True, set to False to allow in-place edits
    Returns:
      modified dataframe 
    """
    out = dataset.copy(deep=True) if copy else dataset
    # remove missing observations
    out["empty_string"] = out[column].fillna("").str.strip().eq("")
    out = out[out["empty_string"] == False]
    out.drop("empty_string", axis=1, inplace=True)
    # expand contractions
    out[column] = out[column].apply(_expand_contractions)
    # tokenization
    out["tokens"] = out[column].apply(_tokenize_text)
    out["tokens_flat"] = out["tokens"].apply(_flatten)
    # correct spelling
    out[new_column] = out["tokens_flat"].apply(_correct_spelling)
    # lemmatization
    out[new_column] = out[new_column].apply(_lemmatize_text)
    # convert to lower case
    out[new_column] = out[new_column].apply(lambda x: [t.lower() for t in x])
    # list of stopwords
    stop_words = set(stopwords.words("english"))
    # most frequent words
    cnt = Counter()
    for tokens in out[new_column]:
        cnt.update(tokens)
    freq_words = set([word for (word, _) in cnt.most_common(n_freq)])
    rare_words = set([w for (w, _) in cnt.most_common()[:-n_rare-1:-1]])
    # remove punctuation
    out[new_column] = out[new_column].apply(_remove_punct)
    # remove stopwords
    out[new_column] = out[new_column].apply(
        lambda x: _remove_words(x, stop_words))
    # remove most frequent words
    out[new_column] = out[new_column].apply(
        lambda x: _remove_words(x, freq_words))
    # remove rare words
    out[new_column] = out[new_column].apply(
        lambda x: _remove_words(x, rare_words))

    return out
