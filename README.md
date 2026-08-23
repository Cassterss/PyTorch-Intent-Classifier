# PyTorch Intent Classifier

A simple text intent classifier built from scratch with PyTorch.

The model classifies commands into 4 intents:

- OPEN_BROWSER
- CLOSE_BROWSER
- VPN_ON
- VPN_OFF

Pipeline:

text → tokenization → vocabulary → padding → embedding → neural network → intent

## Technologies

- Python
- PyTorch
- Pandas

## Notes

This project uses a simple word-level tokenizer and mean pooling.

It was built to understand the basics of NLP classification before moving to more advanced architectures such as Transformers.
