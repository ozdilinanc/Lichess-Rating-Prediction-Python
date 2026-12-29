def test_imports():
    import pandas, numpy, sklearn, scipy, matplotlib, seaborn, pyarrow
    assert isinstance(sklearn.__version__, str)
