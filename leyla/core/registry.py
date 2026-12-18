"""Block registry, main pipeline ordering, and inter-block contract validator."""

from __future__ import annotations

from leyla.blocks.base import BaseBlock

MAIN_PIPELINE_ORDER: tuple[str, ...] = (
    "lammps_to_xyz",
    "mace_uncertainty",
    "soap_filter",
    "colvar_fill",
    "cp2k_reftraj",
    "cp2k_to_ase",
    "mace_training",
    "model_selection",
    "model_export",
)

LEGACY_STEP_ORDER: tuple[str, ...] = (
    "lammps_to_xyz",
    "mace_uncertainty",
    "soap_filter",
    "cp2k_reftraj",
    "cp2k_to_ase",
    "mace_training",
    "model_selection",
    "model_export",
)


class ContractValidationError(ValueError):
    """Raised when a requested block sequence violates artifact input/output contracts."""


class BlockRegistry:
    """Registry holding available blocks and validating execution sequences."""

    def __init__(self) -> None:
        self._blocks: dict[str, type[BaseBlock]] = {}

    def register(self, block_cls: type[BaseBlock]) -> None:
        """Register a BaseBlock subclass by its canonical name."""
        if not block_cls.name:
            raise ValueError(f"Block class {block_cls.__name__} must define a non-empty 'name'.")
        if block_cls.category not in ("main", "transversal"):
            raise ValueError(
                f"Block '{block_cls.name}' has invalid category '{block_cls.category}'."
            )
        self._blocks[block_cls.name] = block_cls

    def get(self, name: str) -> BaseBlock:
        """Instantiate and return a registered block by name."""
        if name not in self._blocks:
            available = ", ".join(self._blocks.keys())
            raise KeyError(f"Unknown block '{name}'. Available blocks: {available}")
        return self._blocks[name]()

    def has(self, name: str) -> bool:
        """Return True if a block with this name is registered."""
        return name in self._blocks

    def list_blocks(self, category: str | None = None) -> list[BaseBlock]:
        """Return instantiated blocks ordered with main pipeline first, then transversal."""
        ordered_names: list[str] = [
            name for name in MAIN_PIPELINE_ORDER if name in self._blocks
        ]
        for name in self._blocks:
            if name not in ordered_names:
                ordered_names.append(name)

        blocks = [self.get(name) for name in ordered_names]
        if category is not None:
            return [blk for blk in blocks if blk.category == category]
        return blocks

    def main_pipeline_names(self) -> list[str]:
        """Return canonical main pipeline block names present in the registry."""
        return [name for name in MAIN_PIPELINE_ORDER if name in self._blocks]

    def resolve_range(
        self,
        from_block: str | None = None,
        to_block: str | None = None,
    ) -> list[str]:
        """Resolve a contiguous slice of the main pipeline from `from_block` to `to_block`."""
        main_names = self.main_pipeline_names()
        if not main_names:
            raise ContractValidationError("No main pipeline blocks are registered.")

        start_name = from_block or main_names[0]
        end_name = to_block or main_names[-1]

        if start_name not in main_names:
            raise ContractValidationError(
                f"Unknown --from block '{start_name}'. Valid main blocks: {', '.join(main_names)}"
            )
        if end_name not in main_names:
            raise ContractValidationError(
                f"Unknown --to block '{end_name}'. Valid main blocks: {', '.join(main_names)}"
            )

        start_idx = main_names.index(start_name)
        end_idx = main_names.index(end_name)
        if start_idx > end_idx:
            raise ContractValidationError(
                f"Invalid block range: '{start_name}' comes after '{end_name}' in the main pipeline."
            )
        return main_names[start_idx : end_idx + 1]

    def resolve_legacy_range(self, start: int, end: int) -> list[str]:
        """Resolve legacy 1-based step indices (1-8) to canonical block names (including optional colvar_fill)."""
        max_step = len(LEGACY_STEP_ORDER)
        if start < 1 or end < 1 or start > max_step or end > max_step or start > end:
            raise ContractValidationError(
                f"Invalid step range --start {start} --end {end} (valid range: 1..{max_step})."
            )
        return self.resolve_range(LEGACY_STEP_ORDER[start - 1], LEGACY_STEP_ORDER[end - 1])

    def _producers_for(self, artifact: str) -> list[str]:
        producers: list[str] = []
        for blk in self.list_blocks():
            if artifact in blk.produces:
                producers.append(blk.name)
        return producers

    def validate_sequence(self, block_names: list[str]) -> None:
        """Validate that every block transition satisfies artifact requires/produces contracts."""
        if not block_names:
            raise ContractValidationError("Block sequence cannot be empty.")

        instances: list[BaseBlock] = []
        for name in block_names:
            if not self.has(name):
                available = ", ".join(b.name for b in self.list_blocks())
                raise ContractValidationError(
                    f"Unknown block '{name}'. Registered blocks: {available}"
                )
            instances.append(self.get(name))

        cumulative_produced: set[str] = set(instances[0].produces)
        last_main: BaseBlock | None = instances[0] if instances[0].category == "main" else None

        for idx in range(1, len(instances)):
            curr = instances[idx]
            prev = instances[idx - 1]

            if curr.category == "transversal":
                missing = [req for req in curr.requires if req not in cumulative_produced]
                if missing:
                    missing_str = ", ".join(missing)
                    producers = {art: self._producers_for(art) for art in missing}
                    raise ContractValidationError(
                        f"Invalid block sequence at '{curr.name}': missing required artifact(s) "
                        f"[{missing_str}] from preceding steps. Produced by: {producers}."
                    )
            else:
                source_block = prev if prev.category == "main" else (last_main or prev)
                missing = [req for req in curr.requires if req not in source_block.produces]
                if missing:
                    details = []
                    for art in missing:
                        prods = self._producers_for(art)
                        prod_hint = f" (produced by: {', '.join(prods)})" if prods else ""
                        details.append(f"'{art}'{prod_hint}")
                    raise ContractValidationError(
                        f"Invalid jump '{source_block.name}' -> '{curr.name}': "
                        f"'{curr.name}' requires {', '.join(details)}, "
                        f"but '{source_block.name}' produces {list(source_block.produces)}."
                    )
                last_main = curr

            cumulative_produced.update(curr.produces)


def get_default_registry() -> BlockRegistry:
    """Build and return the default BlockRegistry containing all built-in LEYLA blocks."""
    from leyla.blocks.colvar_fill.block import ColvarFillBlock
    from leyla.blocks.colvar_refine.block import ColvarRefineBlock
    from leyla.blocks.colvar_viz.block import ColvarVizBlock
    from leyla.blocks.cp2k_reftraj.block import Cp2kReftrajBlock
    from leyla.blocks.cp2k_to_ase.block import Cp2kToAseBlock
    from leyla.blocks.lammps_to_xyz.block import LammpsToXyzBlock
    from leyla.blocks.mace_training.block import MaceTrainingBlock
    from leyla.blocks.mace_uncertainty.block import MaceUncertaintyBlock
    from leyla.blocks.mae_eval.block import MaeEvalBlock
    from leyla.blocks.model_export.block import ModelExportBlock
    from leyla.blocks.model_selection.block import ModelSelectionBlock
    from leyla.blocks.soap_filter.block import SoapFilterBlock

    registry = BlockRegistry()
    registry.register(LammpsToXyzBlock)
    registry.register(MaceUncertaintyBlock)
    registry.register(SoapFilterBlock)
    registry.register(ColvarFillBlock)
    registry.register(Cp2kReftrajBlock)
    registry.register(Cp2kToAseBlock)
    registry.register(MaceTrainingBlock)
    registry.register(ModelSelectionBlock)
    registry.register(ModelExportBlock)
    registry.register(MaeEvalBlock)
    registry.register(ColvarVizBlock)
    registry.register(ColvarRefineBlock)
    return registry
