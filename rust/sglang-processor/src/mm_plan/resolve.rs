use serde_json::{Value, json};

use super::minimax_m31::{
    DEFAULT_MERGE_SIZE, DEFAULT_PATCH_SIZE, IMAGE_END_TOKEN, IMAGE_START_TOKEN, IMAGE_TOKEN,
};
use super::{ImagePlanSpec, ImagePlanner, ImageSizePolicy, MinimaxM31ImageSpec};
use crate::ProcessorError;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelConfigs {
    pub config: Value,
    pub preprocessor_config: Option<Value>,
    pub processor_config: Option<Value>,
}

impl ModelConfigs {
    pub fn read(mut json: impl FnMut(&str) -> Option<Value>) -> Self {
        Self {
            config: json("config.json").unwrap_or_default(),
            preprocessor_config: json("preprocessor_config.json"),
            processor_config: json("processor_config.json"),
        }
    }

    fn image_processor_file(&self) -> Value {
        self.preprocessor_config
            .clone()
            .or_else(|| self.processor_config.clone())
            .unwrap_or_else(|| json!({}))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFamily {
    QwenVl,
    Glm5Next,
    MinimaxM31,
    DeepseekV41,
    KimiK3,
}

struct FamilyRow {
    family: ImageFamily,
    name: &'static str,
    architectures: &'static [&'static str],
    image_size: ImageSizePolicy,
}

const FAMILIES: &[FamilyRow] = &[
    FamilyRow {
        family: ImageFamily::QwenVl,
        name: "qwen_vl",
        architectures: &[
            "Qwen2VLForConditionalGeneration",
            "Qwen2_5_VLForConditionalGeneration",
            "Qwen3VLForConditionalGeneration",
            "Qwen3VLMoeForConditionalGeneration",
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen3_5ForCausalLMMTP",
            "Qwen3OmniMoeForConditionalGeneration",
            "Qwen4ExpForConditionalGeneration",
        ],
        image_size: ImageSizePolicy::ExifOriented,
    },
    FamilyRow {
        family: ImageFamily::Glm5Next,
        name: "glm5_next",
        architectures: &["Glm5NextForConditionalGeneration"],
        image_size: ImageSizePolicy::ExifOriented,
    },
    FamilyRow {
        family: ImageFamily::MinimaxM31,
        name: "minimax_m31",
        architectures: &["MiniMaxM3SparseForConditionalGeneration"],
        image_size: ImageSizePolicy::ExifOriented,
    },
    FamilyRow {
        family: ImageFamily::DeepseekV41,
        name: "deepseek_v41",
        architectures: &["DeepseekV4ForCausalLM"],
        image_size: ImageSizePolicy::ExifOriented,
    },
    FamilyRow {
        family: ImageFamily::KimiK3,
        name: "kimi_k3",
        architectures: &[
            "KimiK3ForConditionalGeneration",
            "KimiK31ForConditionalGeneration",
        ],
        image_size: ImageSizePolicy::Stored,
    },
];

const QWEN4_MODEL_TYPES: &[&str] = &["qwen4_moe", "qwen4"];
const QWEN4_ARCHITECTURES: &[&str] = &[
    "Qwen4MoeForConditionalGeneration",
    "Qwen4ForConditionalGeneration",
];

fn architectures(config: &Value) -> Vec<&str> {
    let model_type = config["model_type"].as_str();
    let declared: Vec<&str> = config["architectures"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    if model_type == Some("deepseek_v41") && declared == ["DeepseekV41ForCausalLM"] {
        return vec!["DeepseekV4ForCausalLM"];
    }
    if model_type.is_some_and(|model_type| QWEN4_MODEL_TYPES.contains(&model_type)) {
        return declared
            .into_iter()
            .map(|arch| {
                if QWEN4_ARCHITECTURES.contains(&arch) {
                    "Qwen4ExpForConditionalGeneration"
                } else {
                    arch
                }
            })
            .collect();
    }
    declared
}

impl ImageFamily {
    fn row(self) -> &'static FamilyRow {
        FAMILIES
            .iter()
            .find(|row| row.family == self)
            .expect("every family has a row")
    }

    pub fn detect(config: &Value) -> Option<Self> {
        architectures(config).into_iter().find_map(|arch| {
            FAMILIES
                .iter()
                .find(|row| row.architectures.contains(&arch))
                .map(|row| row.family)
        })
    }

    pub fn name(self) -> &'static str {
        self.row().name
    }

    pub fn image_size(self) -> ImageSizePolicy {
        self.row().image_size
    }
}

impl ImagePlanner {
    pub fn from_model_files(
        configs: &ModelConfigs,
        token_id: &dyn Fn(&str) -> Option<u32>,
    ) -> Result<Option<Self>, ProcessorError> {
        let Some(family) = ImageFamily::detect(&configs.config) else {
            return Ok(None);
        };
        let spec = match family {
            ImageFamily::KimiK3 => return Ok(None),
            ImageFamily::DeepseekV41 if !has_deepseek_vision_tower(&configs.config) => {
                return Ok(None);
            }
            ImageFamily::MinimaxM31 => ImagePlanSpec::MinimaxM31(minimax_spec(configs, token_id)?),
            ImageFamily::QwenVl | ImageFamily::Glm5Next | ImageFamily::DeepseekV41 => {
                dynamo_spec(family, configs)?
            }
        };
        Self::new(spec, family.image_size()).map(Some)
    }
}

fn has_deepseek_vision_tower(config: &Value) -> bool {
    let layers = config
        .get("vision_n_layers")
        .or_else(|| config["vision_config"].get("num_hidden_layers"))
        .and_then(Value::as_u64);
    config["model_type"] == "deepseek_v41"
        && layers.is_some_and(|layers| layers > 0)
        && config["language_model_only"].as_bool() != Some(true)
}

fn declares_mrope(config: &Value) -> bool {
    let text = config.get("text_config").unwrap_or(config);
    ["rope_parameters", "rope_scaling"]
        .iter()
        .find_map(|key| text[*key].as_object().filter(|rope| !rope.is_empty()))
        .is_some_and(|rope| rope.contains_key("mrope_section"))
}

fn minimax_spec(
    configs: &ModelConfigs,
    token_id: &dyn Fn(&str) -> Option<u32>,
) -> Result<MinimaxM31ImageSpec, ProcessorError> {
    let error = |message: String| ProcessorError::Internal(format!("minimax_m31: {message}"));
    if declares_mrope(&configs.config) {
        return Err(error(
            "the checkpoint declares mrope_section, so the engine refuses its images".into(),
        ));
    }
    let id = |token: &str| {
        token_id(token)
            .and_then(|id| i32::try_from(id).ok())
            .ok_or_else(|| error(format!("the tokenizer has no {token:?}")))
    };
    let file = configs.image_processor_file();
    let knobs = file.get("image_processor").unwrap_or(&file);
    let size = |key: &str, default: u32| match knobs.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| error(format!("image processor {key} = {value} is not a u32"))),
    };
    Ok(MinimaxM31ImageSpec {
        image_token_id: id(IMAGE_TOKEN)?,
        image_start_token_id: id(IMAGE_START_TOKEN)?,
        image_end_token_id: id(IMAGE_END_TOKEN)?,
        patch_size: size("patch_size", DEFAULT_PATCH_SIZE)?,
        merge_size: size("merge_size", DEFAULT_MERGE_SIZE)?,
    })
}

#[cfg(feature = "mm")]
fn dynamo_spec(
    family: ImageFamily,
    configs: &ModelConfigs,
) -> Result<ImagePlanSpec, ProcessorError> {
    use dynamo_multimodal::registry::{ProcessorSpec, spec_from_hf_configs};

    let error = |message: String| ProcessorError::Internal(format!("{}: {message}", family.name()));
    let mut config = configs.config.clone();
    if config["model_type"]
        .as_str()
        .is_some_and(|model_type| QWEN4_MODEL_TYPES.contains(&model_type))
    {
        config["model_type"] = "qwen4_exp".into();
    }
    let mut knobs = configs.image_processor_file();
    if family == ImageFamily::QwenVl
        && let Some(fields) = knobs.as_object_mut()
        && fields
            .get("auto_map")
            .is_some_and(|auto_map| auto_map.get("AutoImageProcessor").is_none())
    {
        fields.remove("auto_map");
    }
    let spec = spec_from_hf_configs(&config.to_string(), &knobs.to_string())
        .map_err(|cause| error(cause.to_string()))?;
    let resolved = matches!(
        (&spec, family),
        (ProcessorSpec::QwenVl(_), ImageFamily::QwenVl)
            | (ProcessorSpec::Glm5Next(_), ImageFamily::Glm5Next)
            | (ProcessorSpec::DeepseekV41(_), ImageFamily::DeepseekV41)
    );
    if !resolved {
        return Err(error(
            "the model files resolve to another Dynamo family".into(),
        ));
    }
    super::DynamoImageSpec::new(spec).map(ImagePlanSpec::Dynamo)
}

#[cfg(not(feature = "mm"))]
fn dynamo_spec(family: ImageFamily, _: &ModelConfigs) -> Result<ImagePlanSpec, ProcessorError> {
    Err(ProcessorError::Internal(format!(
        "{}: planning this family needs the mm feature",
        family.name()
    )))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    use super::super::minimax_m31::DEFAULT_IMAGE_LONG_SIDE;
    use super::*;

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mm_plan")
    }

    fn read(dir: &Path, file: &str) -> Option<Value> {
        let text = std::fs::read_to_string(dir.join(file)).ok()?;
        Some(serde_json::from_str(&text).unwrap_or_else(|error| panic!("{file}: {error}")))
    }

    fn checkpoint(name: &str) -> (ModelConfigs, HashMap<String, u32>) {
        let dir = fixtures().join(name);
        assert!(dir.is_dir(), "{name}");
        let configs = ModelConfigs::read(|file| read(&dir, file));
        let tokens = read(&dir, "added_tokens.json")
            .map(|tokens| serde_json::from_value(tokens).unwrap())
            .unwrap_or_default();
        (configs, tokens)
    }

    fn validated() -> serde_json::Map<String, Value> {
        let specs = read(&fixtures(), "specs.json").unwrap();
        specs.as_object().unwrap().clone()
    }

    fn resolve(name: &str) -> Result<Option<ImagePlanner>, ProcessorError> {
        let (configs, tokens) = checkpoint(name);
        ImagePlanner::from_model_files(&configs, &|token| tokens.get(token).copied())
    }

    #[test]
    fn checkpoints_resolve_to_their_family() {
        for (name, want) in validated() {
            let (configs, _) = checkpoint(&name);
            assert_eq!(
                ImageFamily::detect(&configs.config).map(ImageFamily::name),
                want["family"].as_str(),
                "{name}"
            );
        }
    }

    #[test]
    fn minimax_spec_equals_the_validated_one() {
        let want = &validated()["MiniMax-M3.1-Flash"]["image"];
        let planner = resolve("MiniMax-M3.1-Flash").unwrap().unwrap();
        assert_eq!(planner.image_size(), ImageSizePolicy::ExifOriented);
        let field = |key: &str| want[key].as_i64().unwrap();
        assert_eq!(
            planner.spec(),
            &ImagePlanSpec::MinimaxM31(MinimaxM31ImageSpec {
                image_token_id: field("image_token_id") as i32,
                image_start_token_id: field("image_start_token_id") as i32,
                image_end_token_id: field("image_end_token_id") as i32,
                patch_size: field("patch_size") as u32,
                merge_size: field("merge_size") as u32,
            })
        );
        assert_eq!(
            field("default_long_side"),
            i64::from(DEFAULT_IMAGE_LONG_SIDE)
        );
    }

    #[cfg(feature = "mm")]
    #[test]
    fn dynamo_specs_equal_the_validated_ones() {
        use super::super::tests::dynamo_planner;

        let mut checked = 0;
        for (name, want) in validated() {
            let image = &want["image"];
            if image.is_null() || want["family"] == "minimax_m31" {
                continue;
            }
            let planner = resolve(&name)
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .unwrap_or_else(|| panic!("{name}: no planner"));
            let validated = dynamo_planner(image, ImageSizePolicy::ExifOriented).unwrap();
            assert_eq!(planner, validated, "{name}");
            checked += 1;
        }
        assert_eq!(checked, 11);
    }

    #[cfg(not(feature = "mm"))]
    #[test]
    fn dynamo_families_need_the_mm_feature() {
        for name in ["Qwen3.8-Flash-Next", "GLM-5.3-Flash", "DeepSeek-V4.1-Flash"] {
            assert!(resolve(name).is_err(), "{name}");
        }
    }

    #[test]
    fn checkpoints_without_a_planner() {
        for (name, want) in validated() {
            if want["image"].is_null() {
                assert_eq!(resolve(&name), Ok(None), "{name}");
            }
        }
    }

    #[test]
    fn qwen4_checkpoints_resolve_as_qwen4_exp() {
        let (configs, _) = checkpoint("Qwen4-35B-A3B");
        assert_eq!(configs.config["model_type"], "qwen4_moe");
        assert_eq!(
            architectures(&configs.config),
            ["Qwen4ExpForConditionalGeneration"]
        );
        let mut qwen4 = configs.config.clone();
        qwen4["model_type"] = "qwen4_dense".into();
        assert_eq!(ImageFamily::detect(&qwen4), None);
    }

    #[test]
    fn deepseek_needs_a_vision_tower() {
        let (configs, _) = checkpoint("DeepSeek-V4.1-Flash");
        assert_eq!(architectures(&configs.config), ["DeepseekV4ForCausalLM"]);
        assert!(has_deepseek_vision_tower(&configs.config));
        let mut language_only = configs.config.clone();
        language_only["language_model_only"] = true.into();
        let mut no_layers = configs.config.clone();
        no_layers["vision_config"]["num_hidden_layers"] = 0.into();
        let mut v4 = configs.config.clone();
        v4["model_type"] = "deepseek_v4".into();
        for config in [language_only, no_layers, v4] {
            assert!(!has_deepseek_vision_tower(&config), "{config}");
            let configs = ModelConfigs {
                config,
                ..ModelConfigs::default()
            };
            assert_eq!(
                ImagePlanner::from_model_files(&configs, &|_| None),
                Ok(None)
            );
        }
    }

    #[test]
    fn minimax_refuses_what_the_engine_refuses() {
        let (configs, tokens) = checkpoint("MiniMax-M3.1-Flash");
        let lookup = |token: &str| tokens.get(token).copied();
        let mut mrope = configs.clone();
        mrope.config["text_config"]["rope_scaling"] = json!({"mrope_section": [16, 24, 24]});
        assert!(ImagePlanner::from_model_files(&mrope, &lookup).is_err());
        let missing = |token: &str| (token != IMAGE_END_TOKEN).then(|| lookup(token)).flatten();
        assert!(ImagePlanner::from_model_files(&configs, &missing).is_err());
        let mut merge = configs.clone();
        merge.preprocessor_config.as_mut().unwrap()["merge_size"] = 4.into();
        let planner = ImagePlanner::from_model_files(&merge, &lookup)
            .unwrap()
            .unwrap();
        let want = MinimaxM31ImageSpec {
            image_token_id: 200025,
            image_start_token_id: 200029,
            image_end_token_id: 200030,
            patch_size: 14,
            merge_size: 4,
        };
        assert_eq!(planner.spec(), &ImagePlanSpec::MinimaxM31(want));
    }

    #[test]
    fn families_carry_the_engine_image_size() {
        for row in FAMILIES {
            let want = match row.family {
                ImageFamily::KimiK3 => ImageSizePolicy::Stored,
                _ => ImageSizePolicy::ExifOriented,
            };
            assert_eq!(row.family.image_size(), want, "{}", row.name);
        }
        assert_eq!(ImageFamily::detect(&Value::Null), None);
        assert_eq!(
            ImageFamily::detect(&json!({"architectures": ["LlamaForCausalLM"]})),
            None
        );
    }
}
