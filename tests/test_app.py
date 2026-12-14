import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from streamlit.testing.v1 import AppTest


DATASET_PATH = Path("data/raw/herg_karim.csv")


def select_molecule_page(app, label="Choose a molecule"):
    app.radio[0].set_value(label).run(timeout=15)


def project_review_app(tmp_path):
    model_path = tmp_path / "project_review_model.joblib"
    joblib.dump({"decision_threshold": 0.36330290652749103}, model_path)
    source = Path("src/app.py").read_text(encoding="utf-8")
    model_path_setting = (
        'MODEL_PATH = Path(__file__).resolve().parents[1] / "models/herg_model.joblib"'
    )
    assert model_path_setting in source
    test_app_path = tmp_path / "project_review_app.py"
    test_app_path.write_text(
        source.replace(
            model_path_setting,
            f"MODEL_PATH = Path({str(model_path)!r})",
        ),
        encoding="utf-8",
    )
    return AppTest.from_file(str(test_app_path)).run(timeout=20)


@pytest.mark.parametrize("include_descriptors", [False, True])
def test_app_uses_saved_threshold_instead_of_classifier_default(tmp_path, include_descriptors):
    # A 0.6 score is class 1 by default, but class 0 at the saved 0.7 threshold.
    model = RandomForestClassifier(n_estimators=1, bootstrap=False, random_state=42).fit(
        np.zeros((5, 2054 if include_descriptors else 2048)), [0, 0, 1, 1, 1]
    )
    model_path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "positive_label": 1,
                 "fingerprint_radius": 2, "fingerprint_bits": 2048,
                 "decision_threshold": 0.7,
                 "include_descriptors": include_descriptors}, model_path)
    source = Path("src/app.py").read_text(encoding="utf-8").replace(
        'MODEL_PATH = Path(__file__).resolve().parents[1] / "models/herg_model.joblib"',
        f"MODEL_PATH = Path({str(model_path)!r})",
    ).replace(
        'DATASET_PATH = Path(__file__).resolve().parents[1] / "data/raw/herg_karim.csv"',
        f"DATASET_PATH = Path({str(tmp_path / 'missing.csv')!r})",
    )
    test_app_path = tmp_path / "test_app.py"
    test_app_path.write_text(source, encoding="utf-8")
    app = AppTest.from_file(str(test_app_path)).run(timeout=15)
    select_molecule_page(app)
    app.text_input[0].set_value("CCO")
    next(
        button for button in app.button if button.label == "Explore molecule"
    ).click().run(timeout=15)
    assert not app.exception
    assert any(metric.value == "Not predicted as a hERG inhibitor" for metric in app.metric)
    assert any("0.700" in caption.value for caption in app.caption)
    properties = next(table.value for table in app.table if len(table.value) == 6)
    assert list(properties.columns) == ["Property", "Value", "What it means"]
    assert "molecule's total mass" in properties.iloc[0]["What it means"]


def test_app_can_switch_to_russian():
    app = AppTest.from_file("src/app.py").run(timeout=15)

    app.selectbox[0].select("🇷🇺 Русский").run(timeout=15)
    select_molecule_page(app, "Выбрать молекулу")

    assert any(title.value == "Прогноз ингибирования hERG" for title in app.title)
    if app.text_input:
        assert app.text_input[0].label == "SMILES соединения"
    else:
        assert any(box.label == "SMILES соединения" for box in app.selectbox)


def test_app_can_switch_to_armenian():
    app = AppTest.from_file("src/app.py").run(timeout=15)

    app.selectbox[0].select("🇦🇲 Հայերեն").run(timeout=15)
    select_molecule_page(app, "Ընտրել մոլեկուլը")

    assert app.query_params["lang"] == ["hy"]
    assert any(title.value == "hERG-ի արգելակման կանխատեսում" for title in app.title)
    if app.text_input:
        assert app.text_input[0].label == "Միացության SMILES"
    else:
        assert any(box.label == "Միացության SMILES" for box in app.selectbox)


def test_app_restores_language_from_url_after_reload():
    saved_url_params = {"lang": ["hy"]}
    app = AppTest.from_file("src/app.py")
    app.query_params.update(saved_url_params)
    app.run(timeout=15)

    assert app.selectbox[0].value == "🇦🇲 Հայերեն"
    assert any(title.value == "hERG-ի արգելակման կանխատեսում" for title in app.title)

    reloaded_app = AppTest.from_file("src/app.py")
    reloaded_app.query_params.update(app.query_params)
    reloaded_app.run(timeout=15)

    assert reloaded_app.selectbox[0].value == "🇦🇲 Հայերեն"
    assert any(
        title.value == "hERG-ի արգելակման կանխատեսում"
        for title in reloaded_app.title
    )


def test_app_shows_calculated_property_explanations_in_armenian(tmp_path):
    source = Path("src/app.py").read_text(encoding="utf-8").replace(
        'MODEL_PATH = Path(__file__).resolve().parents[1] / "models/herg_model.joblib"',
        f"MODEL_PATH = Path({str(tmp_path / 'missing.joblib')!r})",
    ).replace(
        'DATASET_PATH = Path(__file__).resolve().parents[1] / "data/raw/herg_karim.csv"',
        f"DATASET_PATH = Path({str(tmp_path / 'missing.csv')!r})",
    )
    test_app_path = tmp_path / "test_app.py"
    test_app_path.write_text(source, encoding="utf-8")
    app = AppTest.from_file(str(test_app_path)).run(timeout=15)
    app.selectbox[0].select("🇦🇲 Հայերեն").run(timeout=15)
    select_molecule_page(app, "Ընտրել մոլեկուլը")
    app.text_input[0].set_value("CCO")
    next(
        button for button in app.button
        if button.label == "Ուսումնասիրել մոլեկուլը"
    ).click().run(timeout=15)

    assert not app.exception
    properties = next(table.value for table in app.table if len(table.value) == 6)
    assert list(properties.columns) == ["Հատկություն", "Արժեք", "Ինչ է նշանակում"]
    assert "ընդհանուր զանգվածը" in properties.iloc[0]["Ինչ է նշանակում"]


def test_model_evaluation_has_armenian_presentation_summary(tmp_path):
    model_path = tmp_path / "model.joblib"
    joblib.dump(
        {
            "model_name": "Test RF",
            "train_size": 4,
            "test_size": 2,
            "cv_folds": 2,
            "cv_metrics": {"Test RF": {"auprc": {"mean": 0.8, "std": 0.1}}},
            "test_metrics": {"auprc": 0.8, "roc_auc": 0.75, "f1": 0.7},
            "test_confusion": {
                "true_negatives": 1,
                "false_positives": 0,
                "false_negatives": 1,
                "true_positives": 0,
            },
            "decision_threshold": 0.6,
            "threshold_selection": {"criterion": "precision", "min_precision": 0.9},
            "threshold_test_metrics": {
                "auprc": 0.8,
                "roc_auc": 0.75,
                "precision": 0.914,
                "recall": 0.5,
                "f1": 0.64,
            },
            "threshold_test_confusion": {
                "true_negatives": 1,
                "false_positives": 0,
                "false_negatives": 1,
                "true_positives": 0,
            },
            "selection_metric": "recall_at_precision",
            "model_selection_min_precision": 0.9,
            "candidate_thresholds": {},
        },
        model_path,
    )
    source = Path("src/app.py").read_text(encoding="utf-8").replace(
        'MODEL_PATH = Path(__file__).resolve().parents[1] / "models/herg_model.joblib"',
        f"MODEL_PATH = Path({str(model_path)!r})",
    ).replace(
        'DATASET_PATH = Path(__file__).resolve().parents[1] / "data/raw/herg_karim.csv"',
        f"DATASET_PATH = Path({str(tmp_path / 'missing.csv')!r})",
    )
    test_app_path = tmp_path / "test_app.py"
    test_app_path.write_text(source, encoding="utf-8")
    app = AppTest.from_file(str(test_app_path)).run(timeout=15)
    app.selectbox[0].select("🇦🇲 Հայերեն").run(timeout=15)
    app.radio[0].set_value("Մոդելի գնահատում").run(timeout=15)

    assert not app.exception
    assert any(metric.value == "91.4%" for metric in app.metric)
    assert any(metric.value == "50.0%" for metric in app.metric)
    assert any("Կարող եք ասել" in item.value for item in app.markdown)
    assert any("անկախ թեստային արդյունքներ չեն" in item.value for item in app.warning)
    assert not any("Հատկանիշների փորձ" in item.value for item in app.header)


def test_app_displays_feature_study_in_armenian(tmp_path):
    model_path = tmp_path / "model.joblib"
    joblib.dump(
        {
            "model_name": "Test RF",
            "train_size": 4,
            "test_size": 2,
            "cv_folds": 2,
            "cv_metrics": {"Test RF": {"auprc": {"mean": 0.8, "std": 0.1}}},
            "test_metrics": {"auprc": 0.8, "roc_auc": 0.75},
            "test_confusion": {
                "true_negatives": 1,
                "false_positives": 0,
                "false_negatives": 1,
                "true_positives": 0,
            },
            "decision_threshold": 0.6,
            "threshold_selection": {"criterion": "precision", "min_precision": 0.9},
            "threshold_test_metrics": {"precision": 0.91, "recall": 0.5},
            "threshold_test_confusion": {
                "true_negatives": 1,
                "false_positives": 0,
                "false_negatives": 1,
                "true_positives": 0,
            },
            "selection_metric": "auprc",
        },
        model_path,
    )
    baseline = {
        "candidate": "Binary Morgan + six descriptors",
        "oof_precision": 0.721957,
        "oof_recall": 0.900298,
        "decision_threshold": 0.363303,
        "oof_fn": 536,
        "fold_recall_range": [0.891348, 0.917614],
    }
    winner = {
        "candidate": "Count Morgan + six descriptors",
        "oof_precision": 0.725964,
        "oof_recall": 0.900298,
        "decision_threshold": 0.360418,
        "oof_fn": 536,
        "fold_recall_range": [0.891348, 0.914773],
    }
    study_path = tmp_path / "feature_study.json"
    study_path.write_text(
        json.dumps(
            {
                "ranking": [winner, baseline],
                "selected_candidate": winner["candidate"],
                "selected_candidate_test_result": {
                    "test_precision": 0.7442,
                    "test_recall": 0.908346,
                    "test_fp": 419,
                    "test_fn": 123,
                },
            }
        ),
        encoding="utf-8",
    )
    source = (
        Path("src/app.py")
        .read_text(encoding="utf-8")
        .replace(
            'MODEL_PATH = Path(__file__).resolve().parents[1] / "models/herg_model.joblib"',
            f"MODEL_PATH = Path({str(model_path)!r})",
        )
        .replace(
            'DATASET_PATH = Path(__file__).resolve().parents[1] / "data/raw/herg_karim.csv"',
            f"DATASET_PATH = Path({str(tmp_path / 'missing.csv')!r})",
        )
        .replace(
            'Path(__file__).resolve().parents[1] / "data/processed/feature_study.json"',
            f"Path({str(study_path)!r})",
        )
    )
    test_app_path = tmp_path / "test_app.py"
    test_app_path.write_text(source, encoding="utf-8")
    app = AppTest.from_file(str(test_app_path)).run(timeout=15)
    app.selectbox[0].select("🇦🇲 Հայերեն").run(timeout=15)
    app.radio[0].set_value("Հատկանիշների փորձ").run(timeout=15)
    app.expander[0].proto.expanded = True
    app.run(timeout=15)

    assert not app.exception
    assert any("Հատկանիշների փորձ" in item.value for item in app.header)
    assert any("Ի՞նչ տեղեկությունն է օգնում գտնել" in item.value for item in app.header)
    assert not any("Վերջնական թեստի արդյունքները" in item.value for item in app.subheader)
    assert [
        item.value for item in app.subheader
        if item.value.startswith(("1.", "2.", "3.", "4."))
    ] == [
        "1. Սկսում ենք Binary Morgan + 6 descriptor տարբերակից",
        "2. Fingerprint, descriptor-ներ, թե՞ երկուսը միասին",
        "3. Օգնո՞ւմ են կառուցվածքի երեք լրացուցիչ հաշվարկները",
        "4. Binary Morgan-ի և Count Morgan-ի համեմատությունը",
    ]
    descriptor_ablation_explanation = next(
        item.value for item in app.markdown
        if "Սա ելակետային տարբերակն է" in item.value
    )
    assert "Binary Morgan fingerprint-ը և բոլոր 6 descriptor-ները" in descriptor_ablation_explanation
    assert "ոչ թե մեկ մոլեկուլի մեկ արժեքը" in descriptor_ablation_explanation
    assert "cLogP-ը" in descriptor_ablation_explanation
    assert len(app.get("arrow_vega_lite_chart")) == 4
    assert any("Count Morgan" in str(table.value) for table in app.dataframe)
    assert any("74.42%" == metric.value for metric in app.metric)
    assert any("նոր, անկախ test տվյալներ" in item.value for item in app.info)
    glossary = "\n".join(item.value for item in app.expander[0].markdown)
    assert "Հատկանիշ" in glossary
    assert "ահազանգերի բաժին" in glossary
    assert "յուրաքանչյուր նյութ կանխատեսվում է" in glossary
    assert "Binary Morgan" in glossary
    assert "Count Morgan" in glossary
    assert "հանդիպում է 3 անգամ" in glossary
    app.expander[1].proto.expanded = True
    app.run(timeout=15)
    literature_note = "\n".join(
        item.value for item in app.expander[1].markdown
    )
    assert "0.930" in literature_note

    for language, page_label, expected_heading, expected_term in [
        ("🇬🇧 English", "Feature study", "What information helps", "Score cutoff"),
        (
            "🇷🇺 Русский",
            "Исследование признаков",
            "Какая информация помогает",
            "Порог",
        ),
    ]:
        app.selectbox[0].select(language).run(timeout=15)
        app.radio[0].set_value(page_label).run(timeout=15)
        assert not app.exception
        assert any(expected_heading in item.value for item in app.header)
        app.expander[0].proto.expanded = True
        app.run(timeout=15)
        other_language_glossary = "\n".join(
            item.value for item in app.expander[0].markdown
        )
        assert expected_term in other_language_glossary
        assert "Binary Morgan" in other_language_glossary
        assert "Count Morgan" in other_language_glossary


def test_project_about_page_is_default_and_shows_full_armenian_overview(tmp_path):
    app = project_review_app(tmp_path)

    assert app.radio[0].value == "About the project"
    app.selectbox[0].select("🇦🇲 Հայերեն").run(timeout=20)
    app.radio[0].set_value("Նախագծի մասին").run(timeout=20)

    assert not app.exception
    assert any(item.value == "Նախագծի մասին" for item in app.header)
    assessment = "\n".join(item.value for item in app.markdown)
    assert "Ի՞նչ է իմ նախագիծը" in assessment
    assert "Ինչպե՞ս է աշխատում նախագիծը" in assessment
    assert "herg-flow-card" in assessment
    assert "2. Քիմիական կառուցվածքի վերլուծություն" in assessment
    assert "Molecular fingerprints և 6 descriptors" in assessment
    assert "3. Machine Learning մոդել" in assessment
    assert "Random Forest՝ 600 ծառով" in assessment
    assert "Որոշման շեմը՝ 0.363303" in assessment
    assert "herg-flow-outcomes" in assessment
    assert "Inhibitor" in assessment
    assert "Non-inhibitor" in assessment
    assert "2-րդ քայլը՝ պարզ ասած" in assessment
    assert "Տվյալները՝ dataset" in assessment
    assert "Ինչպե՞ս եմ թվայնացրել քիմիական կառուցվածքը" in assessment
    assert "Ինչպե՞ս եմ գնահատել մոդելը" in assessment
    assert "Threshold-ի ընտրություն" in assessment
    assert "պատկերացրու 600 որոշման ծառ" in assessment
    assert "Վերջնական արդյունքները" in assessment
    assert "Ի՞նչ փորձեր եմ արել հատկանիշների ազդեցությունը հասկանալու համար" in assessment
    assert "cLogP-ը հանելիս precision-ն ամենաշատը նվազեց" in assessment
    assert "72.60% precision և 90.03% recall" in assessment
    assert "74.42% precision և 90.83% recall" in assessment
    assert "assessment-grid" in assessment
    assert "assessment-bars" in assessment
    assert "assessment-glossary" in assessment
    assert "13,445" in assessment
    assert "10,765" in assessment
    assert "Կեղծ ահազանգ" in assessment
    assert "73.82%" in assessment
    assert "90.76%" in assessment
    assert "124 false negative" in assessment
    assert "25.62%" in assessment
    assert "0.642487" in assessment
    assert "285,545" in assessment
    assert "13.19%" in assessment
    assert "Scaffold-disjoint" in assessment
    assert "assessment-table" in assessment
    assert "49.97%" in assessment
    assert "74.63%" in assessment
    assert "64.35%" in assessment
    assert "57.91%" in assessment
    assert "91,202" in assessment
    assert "126-ում (81.29%)" in assessment
    assert "հետադարձորեն" in assessment
    assert "Մոլեկուլի կառուցվածքը տեքստով գրելու կարճ ձև" in assessment
    assert not any("Հատկանիշների փորձ․ ի՞նչն է օգնում" in item.value for item in app.header)

    assert any("ամինոֆենոլի օրինակ" in item.value for item in app.caption)
    assert any(
        "ամինո խմբում" in item.value and "հիդրօքսիլ խմբում" in item.value
        for item in app.caption
    )
    assert any("Count Morgan-ը պահում է" in item.value for item in app.markdown)
    assert len(app.metric) >= 6
    atom_selector = next(
        box for box in app.selectbox
        if box.label == "Ո՞ր ատոմի համարն ուսումնասիրել"
    )
    atom_selector.select(0).run(timeout=20)
    assert not app.exception
    assert any("Ընտրված է՝ 0 — N — ազոտ" in item.value for item in app.caption)
    radius_selector = next(
        box for box in app.selectbox if box.label == "Morgan-ի շառավիղը"
    )
    assert radius_selector.value == 1
    radius_selector.select(0).run(timeout=20)
    assert not app.exception
    assert any("0 — միայն ատոմը" in item.value for item in app.caption)


def test_project_about_page_handles_missing_model(tmp_path):
    source = Path("src/app.py").read_text(encoding="utf-8").replace(
        'MODEL_PATH = Path(__file__).resolve().parents[1] / "models/herg_model.joblib"',
        f"MODEL_PATH = Path({str(tmp_path / 'missing_model.joblib')!r})",
    )
    test_app_path = tmp_path / "test_app.py"
    test_app_path.write_text(source, encoding="utf-8")
    app = AppTest.from_file(str(test_app_path)).run(timeout=20)
    app.selectbox[0].select("🇦🇲 Հայերեն").run(timeout=20)

    assert not app.exception
    assert any(item.value == "Նախագծի մասին" for item in app.radio)
    assert any(
        "Ուսուցանված մոդելը չի գտնվել" in item.value
        for item in app.warning
    )


@pytest.mark.parametrize(
    "language,page_label",
    [
        ("🇬🇧 English", "About the project"),
        ("🇷🇺 Русский", "О проекте"),
    ],
)
def test_project_assessment_page_renders_in_other_languages(
    tmp_path, language, page_label
):
    app = project_review_app(tmp_path)

    app.selectbox[0].select(language).run(timeout=20)
    app.radio[0].set_value(page_label).run(timeout=20)

    assert not app.exception
    assert any(item.value == page_label for item in app.header)
    assessment = "\n".join(item.value for item in app.markdown)
    expected_intro = (
        "What is this project?"
        if language == "🇬🇧 English"
        else "Что это за проект?"
    )
    expected_feature = (
        "Removing cLogP caused the largest one-at-a-time precision drop"
        if language == "🇬🇧 English"
        else "При исключении cLogP precision снизился сильнее всего"
    )
    assert expected_intro in assessment
    assert expected_feature in assessment
    assert "herg-flow-card" in assessment
    assert (
        "2. Chemical structure analysis"
        if language == "🇬🇧 English"
        else "2. Анализ химической структуры"
    ) in assessment
    assert (
        "Morgan fingerprints and 6 descriptors"
        if language == "🇬🇧 English"
        else "Morgan fingerprints и 6 дескрипторов"
    ) in assessment
    assert "0.642487" in assessment
    assert (
        "imagine 600 decision trees"
        if language == "🇬🇧 English"
        else "представьте 600 деревьев решений"
    ) in assessment
    assert "72.60%" in assessment or "72,60%" in assessment
    assert "90.83%" in assessment or "90,83%" in assessment
    assert (
        "73.82%" if language == "🇬🇧 English" else "73,82%"
    ) in assessment
    assert (
        "90.76%" if language == "🇬🇧 English" else "90,76%"
    ) in assessment
    assert "2,054" in assessment or "2 054" in assessment
    assert "assessment-grid" in assessment
    assert "assessment-bars" in assessment
    assert "assessment-glossary" in assessment
    assert (
        "A text shorthand for writing a molecule"
        if language == "🇬🇧 English"
        else "Краткая текстовая запись структуры молекулы."
    ) in assessment
    assert (
        "285,545" if language == "🇬🇧 English" else "285 545"
    ) in assessment
    assert (
        "25.62%" if language == "🇬🇧 English" else "25,62%"
    ) in assessment
    assert (
        "8.95%" if language == "🇬🇧 English" else "8,95%"
    ) in assessment
    assert (
        "68.86%" if language == "🇬🇧 English" else "68,86%"
    ) in assessment
    assert (
        "13.19%" if language == "🇬🇧 English" else "13,19%"
    ) in assessment
    assert "assessment-table" in assessment
    assert (
        "49.97%" if language == "🇬🇧 English" else "49,97%"
    ) in assessment
    assert (
        "126 cases (81.29%)"
        if language == "🇬🇧 English"
        else "126 случаях (81,29%)"
    ) in assessment
    expected_explorer = (
        "Select an atom and radius"
        if language == "🇬🇧 English"
        else "Выберите атом и радиус"
    )
    assert any(expected_explorer in item.value for item in app.caption)
    assert len(app.metric) >= 6


def test_enter_new_switches_compound_dropdown_to_smiles_text():
    app = AppTest.from_file("src/app.py").run()
    select_molecule_page(app)

    enter_new_button = next(
        (button for button in app.button if button.label == "Enter new"), None
    )
    if enter_new_button is not None:
        enter_new_button.click().run()

    assert app.text_input[0].label == "Compound SMILES"


@pytest.mark.skipif(not DATASET_PATH.is_file(), reason="Dataset is not downloaded")
def test_sorted_dropdown_contains_dataset_and_can_submit_compound():
    app = AppTest.from_file("src/app.py").run()
    select_molecule_page(app)
    selector = next(
        box for box in app.selectbox if box.label == "Compound SMILES"
    )
    first_smiles = selector.options[0]

    assert selector.options == sorted(selector.options, key=str.lower)
    selector.select(first_smiles).run()
    next(
        button for button in app.button if button.label == "Explore molecule"
    ).click().run()

    assert not app.exception
    assert any(len(table.value) == 13445 for table in app.dataframe)
    assert any(item.value == "Molecule" for item in app.subheader)
