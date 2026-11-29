//! SPIR-V reflection: what the renderer needs to build pipelines.

use rspirv::dr::{Instruction, Module, Operand};
use rspirv::spirv::{Decoration, Dim, ExecutionMode, ExecutionModel, Op, StorageClass};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

#[derive(Debug)]
pub struct Binding {
    pub binding: u32,
    pub kind: &'static str,
    pub count: String,
    pub name: String,
}

#[derive(Debug)]
pub struct ModuleInfo {
    pub name: String,
    pub entry_point: String,
    pub stage: &'static str,
    pub workgroup_size: [u32; 3],
    pub sets: BTreeMap<u32, BTreeMap<u32, Binding>>,
    pub push_constants_bytes: u32,
}

impl ModuleInfo {
    pub fn write_rust(&self, out: &mut String, spv_file: &str) {
        writeln!(out, "    ShaderModuleInfo {{").unwrap();
        writeln!(out, "        name: {:?},", self.name).unwrap();
        writeln!(out, "        entry_point: {:?},", self.entry_point).unwrap();
        writeln!(out, "        stage: ShaderStage::{},", self.stage).unwrap();
        writeln!(out, "        spirv: include_bytes!({spv_file:?}),").unwrap();
        writeln!(out, "        workgroup_size: {:?},", self.workgroup_size).unwrap();
        writeln!(out, "        descriptor_sets: &[").unwrap();
        for (set, bindings) in &self.sets {
            writeln!(out, "            DescriptorSetInfo {{").unwrap();
            writeln!(out, "                set: {set},").unwrap();
            writeln!(out, "                bindings: &[").unwrap();
            for b in bindings.values() {
                writeln!(
                    out,
                    "                    DescriptorBinding {{ binding: {}, kind: DescriptorKind::{}, count: DescriptorCount::{}, name: {:?} }},",
                    b.binding, b.kind, b.count, b.name
                )
                .unwrap();
            }
            writeln!(out, "                ],").unwrap();
            writeln!(out, "            }},").unwrap();
        }
        writeln!(out, "        ],").unwrap();
        writeln!(
            out,
            "        push_constants_bytes: {},",
            self.push_constants_bytes
        )
        .unwrap();
        writeln!(out, "    }},").unwrap();
    }
}

struct Ctx<'a> {
    defs: HashMap<u32, &'a Instruction>,
    names: HashMap<u32, String>,
    decorations: HashMap<u32, Vec<(Decoration, Vec<u32>)>>,
    member_offsets: HashMap<(u32, u32), u32>,
    constants: HashMap<u32, u32>,
}

impl<'a> Ctx<'a> {
    fn new(module: &'a Module) -> Self {
        let mut defs = HashMap::new();
        let mut constants = HashMap::new();
        for inst in &module.types_global_values {
            if let Some(id) = inst.result_id {
                defs.insert(id, inst);
                if inst.class.opcode == Op::Constant
                    && let Some(Operand::LiteralBit32(v)) = inst.operands.first()
                {
                    constants.insert(id, *v);
                }
            }
        }
        let mut names = HashMap::new();
        for inst in &module.debug_names {
            if inst.class.opcode == Op::Name
                && let (Some(Operand::IdRef(id)), Some(Operand::LiteralString(name))) =
                    (inst.operands.first(), inst.operands.get(1))
            {
                names.insert(*id, name.clone());
            }
        }
        let mut decorations: HashMap<u32, Vec<(Decoration, Vec<u32>)>> = HashMap::new();
        let mut member_offsets = HashMap::new();
        for inst in &module.annotations {
            match inst.class.opcode {
                Op::Decorate => {
                    let target = inst.operands[0].unwrap_id_ref();
                    let decoration = inst.operands[1].unwrap_decoration();
                    let args = inst.operands[2..]
                        .iter()
                        .filter_map(|o| match o {
                            Operand::LiteralBit32(v) => Some(*v),
                            _ => None,
                        })
                        .collect();
                    decorations
                        .entry(target)
                        .or_default()
                        .push((decoration, args));
                }
                Op::MemberDecorate => {
                    let target = inst.operands[0].unwrap_id_ref();
                    let member = inst.operands[1].unwrap_literal_bit32();
                    if inst.operands[2].unwrap_decoration() == Decoration::Offset {
                        member_offsets
                            .insert((target, member), inst.operands[3].unwrap_literal_bit32());
                    }
                }
                _ => {}
            }
        }
        Self {
            defs,
            names,
            decorations,
            member_offsets,
            constants,
        }
    }

    fn decoration(&self, id: u32, d: Decoration) -> Option<&[u32]> {
        self.decorations
            .get(&id)?
            .iter()
            .find(|(dd, _)| *dd == d)
            .map(|(_, args)| args.as_slice())
    }

    fn def(&self, id: u32) -> Result<&'a Instruction, String> {
        self.defs
            .get(&id)
            .copied()
            .ok_or_else(|| format!("no definition for %{id}"))
    }

    /// Size in bytes of a type laid out with explicit offsets/strides.
    fn type_size(&self, id: u32) -> Result<u32, String> {
        let def = self.def(id)?;
        Ok(match def.class.opcode {
            Op::TypeBool => 4,
            Op::TypeInt | Op::TypeFloat => def.operands[0].unwrap_literal_bit32() / 8,
            Op::TypeVector => {
                def.operands[1].unwrap_literal_bit32()
                    * self.type_size(def.operands[0].unwrap_id_ref())?
            }
            Op::TypeMatrix => {
                def.operands[1].unwrap_literal_bit32()
                    * self.type_size(def.operands[0].unwrap_id_ref())?
            }
            Op::TypeArray => {
                let len = self.constants[&def.operands[1].unwrap_id_ref()];
                let stride = match self.decoration(id, Decoration::ArrayStride) {
                    Some(s) => s[0],
                    None => self.type_size(def.operands[0].unwrap_id_ref())?,
                };
                len * stride
            }
            Op::TypeStruct => {
                let mut end = 0;
                for (i, member) in def.operands.iter().enumerate() {
                    let offset = self
                        .member_offsets
                        .get(&(id, i as u32))
                        .copied()
                        .unwrap_or(end);
                    end = end.max(offset + self.type_size(member.unwrap_id_ref())?);
                }
                end
            }
            Op::TypePointer | Op::TypeForwardPointer => 8,
            Op::TypeRuntimeArray => 0,
            other => return Err(format!("size of {other:?} is unknown")),
        })
    }

    /// Classifies a resource type behind a descriptor variable.
    fn resource_kind(
        &self,
        ty: u32,
        storage: StorageClass,
    ) -> Result<(&'static str, String), String> {
        let def = self.def(ty)?;
        match def.class.opcode {
            Op::TypeArray => {
                let (kind, _) = self.resource_kind(def.operands[0].unwrap_id_ref(), storage)?;
                let len = self.constants[&def.operands[1].unwrap_id_ref()];
                Ok((kind, format!("Array({len})")))
            }
            Op::TypeRuntimeArray if storage == StorageClass::UniformConstant => {
                let (kind, _) = self.resource_kind(def.operands[0].unwrap_id_ref(), storage)?;
                Ok((kind, "Runtime".into()))
            }
            Op::TypeImage => {
                let dim = def.operands[1].unwrap_dim();
                let sampled = def.operands[5].unwrap_literal_bit32();
                let kind = match (dim, sampled) {
                    (Dim::DimBuffer, 2) => "StorageTexelBuffer",
                    (Dim::DimBuffer, _) => "UniformTexelBuffer",
                    (_, 2) => "StorageImage",
                    _ => "SampledImage",
                };
                Ok((kind, "One".into()))
            }
            Op::TypeSampler => Ok(("Sampler", "One".into())),
            Op::TypeAccelerationStructureKHR => Ok(("AccelerationStructure", "One".into())),
            Op::TypeStruct => match storage {
                StorageClass::Uniform if self.decoration(ty, Decoration::BufferBlock).is_some() => {
                    Ok(("StorageBuffer", "One".into()))
                }
                StorageClass::Uniform => Ok(("UniformBuffer", "One".into())),
                StorageClass::StorageBuffer => Ok(("StorageBuffer", "One".into())),
                other => Err(format!("struct in storage class {other:?}")),
            },
            Op::TypeSampledImage => {
                Err("combined image samplers are not supported; use separate samplers".into())
            }
            other => Err(format!("unsupported descriptor type {other:?}")),
        }
    }
}

pub fn reflect(name: &str, bytes: &[u8]) -> Result<ModuleInfo, String> {
    let module = rspirv::dr::load_bytes(bytes).map_err(|e| e.to_string())?;
    let ctx = Ctx::new(&module);

    let entry = module
        .entry_points
        .iter()
        .find(|e| {
            let n = e.operands[2].unwrap_literal_string();
            n == name || name.ends_with(&format!("::{n}"))
        })
        .or_else(|| module.entry_points.first())
        .ok_or("no entry point")?;
    let model = entry.operands[0].unwrap_execution_model();
    let function = entry.operands[1].unwrap_id_ref();
    let entry_point = entry.operands[2].unwrap_literal_string().to_owned();
    let interface: Vec<u32> = entry.operands[3..]
        .iter()
        .map(|o| o.unwrap_id_ref())
        .collect();

    let stage = match model {
        ExecutionModel::GLCompute => "Compute",
        ExecutionModel::Vertex => "Vertex",
        ExecutionModel::Fragment => "Fragment",
        ExecutionModel::RayGenerationKHR => "RayGen",
        ExecutionModel::MissKHR => "RayMiss",
        ExecutionModel::ClosestHitKHR => "RayClosestHit",
        ExecutionModel::AnyHitKHR => "RayAnyHit",
        other => return Err(format!("unsupported execution model {other:?}")),
    };

    let mut workgroup_size = [0; 3];
    for mode in &module.execution_modes {
        if mode.operands[0].unwrap_id_ref() == function
            && mode.operands[1].unwrap_execution_mode() == ExecutionMode::LocalSize
        {
            workgroup_size = [
                mode.operands[2].unwrap_literal_bit32(),
                mode.operands[3].unwrap_literal_bit32(),
                mode.operands[4].unwrap_literal_bit32(),
            ];
        }
    }

    let mut sets: BTreeMap<u32, BTreeMap<u32, Binding>> = BTreeMap::new();
    let mut push_constants_bytes = 0;
    for var_id in interface {
        let var = ctx.def(var_id)?;
        if var.class.opcode != Op::Variable {
            continue;
        }
        let storage = var.operands[0].unwrap_storage_class();
        let pointer = ctx.def(var.result_type.unwrap())?;
        let pointee = pointer.operands[1].unwrap_id_ref();

        if storage == StorageClass::PushConstant {
            push_constants_bytes = push_constants_bytes.max(ctx.type_size(pointee)?);
            continue;
        }
        let (Some(set), Some(binding)) = (
            ctx.decoration(var_id, Decoration::DescriptorSet),
            ctx.decoration(var_id, Decoration::Binding),
        ) else {
            continue;
        };
        let (kind, count) = ctx.resource_kind(pointee, storage)?;
        let var_name = ctx.names.get(&var_id).cloned().unwrap_or_default();
        sets.entry(set[0]).or_default().insert(
            binding[0],
            Binding {
                binding: binding[0],
                kind,
                count,
                name: var_name,
            },
        );
    }

    Ok(ModuleInfo {
        name: name.to_owned(),
        entry_point,
        stage,
        workgroup_size,
        sets,
        push_constants_bytes,
    })
}
