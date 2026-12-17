export interface ClinicalInterpretationGuide {
  grade: number;
  shortLabel: string;
  classificationTitle: string;
  predictedClassification: string;
  medicalInterpretation: string;
  clinicalSignificance: string;
  recommendedClinicalReview: string;
}

export const SHORT_CLINICAL_DISCLAIMER =
  "RetinaGuard provides clinical decision-support severity classification only. " +
  "It is not a lesion-detection system, does not generate prescriptions or treatment plans, " +
  "and does not replace a dilated ophthalmic examination or an ophthalmologist's clinical judgement.";

const CLINICAL_GUIDES: Record<number, ClinicalInterpretationGuide> = {
  0: {
    grade: 0,
    shortLabel: "No DR",
    classificationTitle: "Grade 0 — No Apparent Diabetic Retinopathy",
    predictedClassification:
      "The model classified this retinal photograph as Grade 0 (No Apparent Diabetic Retinopathy) on the International Clinical Diabetic Retinopathy (ICDR) severity scale. This represents a screening classification rather than a clinician-confirmed absence of retinal disease.",
    medicalInterpretation:
      "In the ICDR staging framework, Grade 0 corresponds to a retina without visible microvascular abnormalities attributable to diabetes, such as microaneurysms, intraretinal haemorrhages, or exudative changes. Because this model performs whole-image stage classification rather than individual lesion detection, absence of subtle early lesions must be confirmed directly by the clinician.",
    clinicalSignificance:
      "Even when no diabetic retinopathy is apparent on fundus photography, patients with diabetes remain at ongoing risk of developing microvascular retinal changes over time, particularly with prolonged diabetes duration or suboptimal glycaemic and blood pressure control.",
    recommendedClinicalReview:
      "Inspect the original fundus photograph systematically across the optic disc, macula, and all four vascular arcades to verify there are no subtle microaneurysms or macular changes. Correlate with systemic glycaemic and blood pressure history and arrange routine periodic retinal screening in accordance with local hospital protocol.",
  },
  1: {
    grade: 1,
    shortLabel: "Mild",
    classificationTitle: "Grade 1 — Mild Non-Proliferative Diabetic Retinopathy (Mild NPDR)",
    predictedClassification:
      "The model classified this retinal photograph as Grade 1 (Mild Non-Proliferative Diabetic Retinopathy) on the ICDR severity scale. This indicates an automated classification consistent with the earliest stage of non-proliferative retinal microvascular change and requires clinician confirmation.",
    medicalInterpretation:
      "Clinically, Mild NPDR is defined on the ICDR scale by the presence of microaneurysms only—small focal outpouchings of retinal capillaries that appear as tiny round red dots on fundus examination. These features describe the typical textbook criteria for Grade 1 rather than confirmed individual lesions detected by this classifier.",
    clinicalSignificance:
      "Mild NPDR reflects early retinal capillary damage and signals the onset of diabetic microvascular involvement. Although immediate sight-threatening complications are uncommon at this stage alone, progression to moderate retinopathy or diabetic macular oedema can occur without regular follow-up.",
    recommendedClinicalReview:
      "Carefully examine the original fundus photograph, especially around the posterior pole and macula, to confirm whether focal microvascular changes or macular exudation are present. Correlate with visual acuity, systemic metabolic control, and institutional follow-up guidelines for early non-proliferative disease.",
  },
  2: {
    grade: 2,
    shortLabel: "Moderate",
    classificationTitle: "Grade 2 — Moderate Non-Proliferative Diabetic Retinopathy (Moderate NPDR)",
    predictedClassification:
      "The model classified this retinal photograph as Grade 2 (Moderate Non-Proliferative Diabetic Retinopathy) on the ICDR severity scale. This represents an intermediate stage of non-proliferative disease that warrants structured ophthalmic review to confirm true clinical severity.",
    medicalInterpretation:
      "Within the ICDR classification, Moderate NPDR is typically associated with retinal microvascular changes more extensive than isolated microaneurysms—such as dot-and-blot intraretinal haemorrhages, hard exudates (lipid deposits from capillary leakage), or cotton-wool spots (focal nerve fibre layer ischaemia)—without meeting the criteria for Severe NPDR. These represent standard stage characteristics rather than confirmed lesions identified by the model.",
    clinicalSignificance:
      "Moderate NPDR carries a clinically meaningful risk of progression toward severe non-proliferative or proliferative retinopathy, as well as concurrent diabetic macular oedema. Timely ophthalmic assessment is important to establish accurate staging and an appropriate surveillance interval.",
    recommendedClinicalReview:
      "Review the original fundus image closely for haemorrhage distribution across the four retinal quadrants, proximity of any exudative changes to the fovea, and optic disc appearance. Correlate with best-corrected visual acuity and consider dilated ophthalmic examination and macular optical coherence tomography (OCT) if macular involvement is suspected.",
  },
  3: {
    grade: 3,
    shortLabel: "Severe",
    classificationTitle: "Grade 3 — Severe Non-Proliferative Diabetic Retinopathy (Severe NPDR)",
    predictedClassification:
      "The model classified this retinal photograph as Grade 3 (Severe Non-Proliferative Diabetic Retinopathy) on the ICDR severity scale. This indicates a high-risk pre-proliferative stage classification that requires prompt clinician verification and specialist ophthalmic evaluation.",
    medicalInterpretation:
      "On the ICDR scale, Severe NPDR is classically associated with advanced retinal capillary ischaemia, defined clinically by the 4-2-1 rule (extensive intraretinal haemorrhages in all four quadrants, definite venous beading in two or more quadrants, or prominent intraretinal microvascular abnormalities [IRMA] in at least one quadrant) without frank neovascularisation. These are typical clinical criteria for Grade 3 rather than confirmed findings detected by the classifier.",
    clinicalSignificance:
      "Severe NPDR represents substantial retinal hypoxia and carries a high risk of progression to Proliferative Diabetic Retinopathy within one year. Prompt specialist ophthalmology review is essential to confirm disease severity and determine appropriate monitoring or intervention.",
    recommendedClinicalReview:
      "Inspect all four quadrants of the original fundus photograph for widespread haemorrhages, venous calibre irregularities (beading or looping), and fine irregular intraretinal vessels, while carefully checking the optic disc and major arcades to exclude early neovascularisation. Arrange prompt dilated ophthalmology specialist evaluation and clinical correlation.",
  },
  4: {
    grade: 4,
    shortLabel: "Proliferative DR",
    classificationTitle: "Grade 4 — Proliferative Diabetic Retinopathy (Proliferative DR)",
    predictedClassification:
      "The model classified this retinal photograph as Grade 4 (Proliferative Diabetic Retinopathy) on the ICDR severity scale. This is the most advanced, sight-threatening stage classification on the five-grade scale and requires urgent clinician review and ophthalmology specialist assessment.",
    medicalInterpretation:
      "In clinical ophthalmology, Proliferative Diabetic Retinopathy is characterised by retinal neovascularisation—abnormal, fragile new blood vessels growing on the optic disc (NVD) or elsewhere on the retina (NVE) in response to severe retinal ischaemia—and may be accompanied by vitreous or pre-retinal haemorrhage or fibrovascular proliferation. These describe typical stage-defining features rather than individually confirmed lesions from the model.",
    clinicalSignificance:
      "Proliferative DR poses a major risk of severe, potentially irreversible visual loss due to vitreous haemorrhage, tractional retinal detachment, or neovascular glaucoma. Urgent specialist ophthalmological evaluation is critical once this stage is suspected.",
    recommendedClinicalReview:
      "Examine the optic disc, vascular arcades, and retinal periphery on the original fundus photograph for fine abnormal vessel networks, pre-retinal or vitreous blood, or fibrous tissue, and assess the macula for concurrent involvement. Correlate urgently with visual symptoms and escalate for prompt dilated ophthalmology specialist assessment.",
  },
};

export interface ClinicalInterpretationOptions {
  isUncertain?: boolean;
}

const UNKNOWN_GRADE_GUIDE: ClinicalInterpretationGuide = {
  grade: -1,
  shortLabel: "Unclassified",
  classificationTitle: "Unclassified Severity Grade",
  predictedClassification:
    "A valid five-class ICDR diabetic retinopathy grade could not be resolved for this screening. Rely directly on clinical ophthalmic examination.",
  medicalInterpretation:
    "Because a valid ICDR severity category is unavailable, no stage-specific retinal interpretation can be inferred automatically.",
  clinicalSignificance:
    "Uncategorised automated outputs should never be assumed to indicate absence of diabetic retinopathy.",
  recommendedClinicalReview:
    "Inspect the original retinal photograph directly and perform a standard dilated ophthalmic assessment in accordance with clinical protocol.",
};

const UNCERTAINTY_CLASSIFICATION_ADDENDUM =
  " Note: The model flagged elevated prediction uncertainty for this image, so this classification should be interpreted with heightened caution and verified carefully against the original photograph.";

const UNCERTAINTY_REVIEW_ADDENDUM =
  " Because automated confidence is reduced, direct review of the original retinal photograph and consideration of repeat imaging or dilated clinical examination are especially important.";

export function getClinicalInterpretation(
  grade: number | null | undefined,
  options: ClinicalInterpretationOptions = {}
): ClinicalInterpretationGuide {
  const base =
    typeof grade === "number" && Number.isInteger(grade) && grade in CLINICAL_GUIDES
      ? CLINICAL_GUIDES[grade]
      : UNKNOWN_GRADE_GUIDE;

  if (!options.isUncertain || base.grade < 0) {
    return base;
  }

  return {
    ...base,
    predictedClassification: `${base.predictedClassification}${UNCERTAINTY_CLASSIFICATION_ADDENDUM}`,
    recommendedClinicalReview: `${base.recommendedClinicalReview}${UNCERTAINTY_REVIEW_ADDENDUM}`,
  };
}
