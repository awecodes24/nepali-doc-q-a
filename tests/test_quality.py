from nepali_qa.ingestion import check_quality


def test_number_mixing_digit_sets_is_flagged():
    problems, eligible = check_quality("प्रस्तावित रकम रु 5,५५,०३८ रहेको छ")

    assert problems == ["suspicious number 5,५५,०३८"]
    assert eligible


def test_single_script_numbers_are_accepted():
    text = "मिति २०८३/०९/०६ मा NRB/SID/WORKS/SQ/01/083/84 सम्बन्धी सूचना प्रकाशित"

    assert check_quality(text)[0] == []
