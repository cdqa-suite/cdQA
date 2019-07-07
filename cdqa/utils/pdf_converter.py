import sys
from cdqa.utils.converters import pdf_converter

def main():
    if len(sys.argv) != 3:
        print("Usage: python pdf_converter.py <path-to-folder-with-pdf-files>",
              "<csv-output-path>")
    else:
        data = pdf_converter(sys.argv[1])
        data.to_csv(sys.argv[2])


if __name__ == '__main__':
    main()
