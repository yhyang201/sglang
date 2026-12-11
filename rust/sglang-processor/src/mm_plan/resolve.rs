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
