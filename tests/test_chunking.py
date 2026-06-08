from backend.services.chunking import chunk_pages


def test_chunk_pages_preserves_order_overlap_and_page_metadata() -> None:
    text = " ".join(f"word{i}" for i in range(1, 11))

    chunks = chunk_pages([(3, text)], chunk_words=4, overlap_words=1)

    assert [chunk.page for chunk in chunks] == [3, 3, 3]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]
    assert [chunk.text for chunk in chunks] == [
        "word1 word2 word3 word4",
        "word4 word5 word6 word7",
        "word7 word8 word9 word10",
    ]
