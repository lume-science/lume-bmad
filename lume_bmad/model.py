import logging
from pathlib import Path
from beamphysics import ParticleGroup
from typing import Any
from lume.staged_model import InitialParticlesMixIn, FinalParticlesMixIn
from pytao import Tao, TaoCommandError
from lume_bmad.utils import (
    archive_model,
    get_tao_output_variables,
    TAO_COMB_OUTPUT_NAMES,
    get_tao_comb_output_variables,
)
from lume.actions import ActionModel, ActionVariable
from lume_bmad.actions import TrackTypeAction, BeamAtElementVariable

logger = logging.getLogger(__name__)


class LUMEBmadModel(ActionModel, InitialParticlesMixIn, FinalParticlesMixIn):
    """
    Subclasses ActionModel to create a Bmad model given a tao init file.

    Attributes
    ----------
    device_to_element: dict[str, str]
        Mapping between device PV names and Bmad element names.
    element_to_device: dict[str, str]
        Mapping between Bmad element names and device PV names.
    control_variables: dict[str, Variable]
        Dictionary of control variables that can be read/written.
    read_only_variables: dict[str, Variable]
        Dictionary of read-only output variables.
    supported_variables: dict[str, Variable]
        Dictionary of all supported variables (control + read-only).

    """

    def __init__(
        self,
        tao: Tao,
        action_variables: list[ActionVariable],
        dump_locations: list[str] = [],
        comb_ds_save: float = 0.0,
    ):
        """
        Initialize the Bmad model.

        Arguments
        ---------
        tao: Tao
            Tao object initialized with the desired init file.
        action_variables: list[ActionVariable]
            List of action variables.
        dump_locations: list[str], optional
            List of element names at which to dump the beam distribution in addition to the start and end of the lattice.
        comb_ds_save: float, optional
            Length frequency of dumping tracked beam parameters for tao comb command. Default is 0, which disables comb output.

        """
        self._initial_state: dict[str, Any] | None = None
        self._dump_locations = dump_locations
        self._saved_at_initialized = False
        self._track_start_validated = False

        super().__init__(simulator=tao, action_variables=action_variables)

        self.comb_ds_save = comb_ds_save
        logger.debug("Initializing LUMEBmadModel with comb_ds_save=%s", comb_ds_save)

        # Add model parameters read_only_variables
        model_output_variables = get_tao_output_variables(self.simulator)
        for var in model_output_variables:
            self.register_action_variable(var)

        # add track_type variable to control variables to allow toggling between single particle and beam tracking
        self.register_action_variable(TrackTypeAction())

        # Register dynamic outputs that depend on the current tracking mode.
        self._refresh_dynamic_action_variables()

        logger.info(
            "Initialized LUMEBmadModel ",
        )

    def _get_initial_control_state(self) -> dict[str, Any]:
        """Capture reset values before the first write, without reading outputs."""
        if self._initial_state is None:
            self._initial_state = super()._get(
                [
                    name
                    for name, variable in self.supported_variables.items()
                    if not variable.read_only
                ]
            )
        return self._initial_state

    def _ensure_saved_at_initialized(self) -> None:
        """Lazily initialize saved_at beam locations on first tracking operation."""
        if not self._saved_at_initialized:
            logger.debug("Performing lazy saved_at initialization")
            elements = ",".join(self._dump_locations + ["BEGINNING", "END"])
            self.simulator.cmd(f"set beam saved_at = {elements}")
            self._saved_at_initialized = True

    def _validate_track_start(self) -> None:
        """Validate track_start matches first element in lattice."""
        if not self._track_start_validated:
            logger.debug("Performing lazy track_start validation")
            track_start = self.tao.beam(0)["track_start"]
            lat_names = self.tao.lat_list("*", "ele.name")
            if track_start != lat_names[1]:
                msg = (
                    f"Warning: track_start is set to {track_start}, "
                    f"which is not the first element in the lattice {lat_names[1]}. "
                    "This may lead to unexpected behavior if the initial particles "
                    "are not properly initialized at the track_start element."
                )
                logger.warning(msg)
            self._track_start_validated = True

    @property
    def comb_ds_save(self) -> float:
        """Length interval for Tao comb output saving; zero disables comb output."""
        return self._comb_ds_save

    @comb_ds_save.setter
    def comb_ds_save(self, value: float) -> None:
        self.simulator.cmd(f"set beam comb_ds_save = {value}")
        self._comb_ds_save = value
        if hasattr(self, "_dump_locations"):
            self._refresh_dynamic_action_variables()

    def _refresh_dynamic_action_variables(self) -> None:
        """Synchronize comb and dumped-beam action variables with the current track type."""
        self._ensure_saved_at_initialized()
        self._validate_track_start()

        in_beam_mode = self.simulator.tao_global()["track_type"] == "beam"

        comb_names = list(TAO_COMB_OUTPUT_NAMES)
        if in_beam_mode and self.comb_ds_save != 0:
            for variable in get_tao_comb_output_variables(self.simulator):
                self.register_action_variable(variable)
        else:
            for comb_name in comb_names:
                if comb_name in self.supported_variables:
                    self.unregister_action_variable(comb_name)

        for element_name in self._dump_locations:
            beam_variable_name = f"{element_name}_beam"
            if in_beam_mode:
                self.register_action_variable(
                    BeamAtElementVariable(
                        name=beam_variable_name,
                        element_name=element_name,
                        read_only=True,
                    )
                )
            elif beam_variable_name in self.supported_variables:
                self.unregister_action_variable(beam_variable_name)

    def _set_comb_dump_interval(self) -> None:
        """Reapply the comb-dump interval after Tao resets its beam settings."""
        self.simulator.cmd(f"set beam comb_ds_save = {self.comb_ds_save}")

    def _set(self, values: dict[str, Any]) -> None:
        """
        Internal method to set input variables and compute outputs.

        This method:
        1. Updates input variables in the simulator
        2. Performs calculations to update output variables
        3. Refreshes dynamic output metadata without reading output values

        Parameters
        ----------
        values : dict[str, Any]
            Dictionary of variable names and values to set
        """
        logger.debug("_set called with keys: %s", list(values.keys()))

        self._get_initial_control_state()
        # Snapshot only the controls being changed, before pausing calculations.
        cached_state = super()._get(list(values))

        # set control variables using their respective set methods
        try:
            self.simulator.cmd("set global lattice_calc_on = F")
            super()._set(values)
            # after setting all variables, turn eager mode back on
            self.simulator.cmd("set global lattice_calc_on = T")

            # track_type toggles the set of supported read-only outputs.
            self._refresh_dynamic_action_variables()

        # handle errors specific to Tao commands
        except TaoCommandError as e:
            logger.error(
                "Error setting variables: %s, restoring cached state. Exception: %s",
                values,
                e,
            )
            try:
                self.simulator.cmd("set global lattice_calc_on = F")
                super()._set(cached_state)
            finally:
                self.simulator.cmd("set global lattice_calc_on = T")

            # track_type toggles the set of supported read-only outputs.
            self._refresh_dynamic_action_variables()

            raise

        # handle other errors by re-raising them
        except Exception as e:
            logger.error("Unexpected error setting variables: %s", e)
            # ensure lattice calculations are turned back on after an unexpected error
            self.simulator.cmd("set global lattice_calc_on = T")

            raise

    @property
    def start_element(self):
        """name of element at which beam is initialized for tracking"""
        return (
            self.simulator.beam(0)["track_start"]
            if self.simulator.beam(0)["track_start"] != ""
            else self.simulator.lat_list("*", "ele.name")[0]
        )

    @property
    def end_element(self):
        """name of element at which beam is tracked to"""
        return (
            self.simulator.beam(0)["track_end"]
            if self.simulator.beam(0)["track_end"] != ""
            else self.simulator.lat_list("*", "ele.name")[-1]
        )

    @property
    def initial_particles(self) -> ParticleGroup:
        """initial particle distribution for tracking"""
        if self.simulator.tao_global()["track_type"] == "beam":
            return self.simulator.particles(self.start_element)
        else:
            return None

    @property
    def tao(self) -> Tao:
        """access to the underlying Tao simulator object"""
        return self.simulator

    @initial_particles.setter
    def initial_particles(self, particles: ParticleGroup):
        """
        set the initial particle distribution for tracking

        NOTES: for bmad compatibility, we drift the particles to a fixed z
        value and subtract the mean t coordinate from the
        particle distribution

        The initial-particle file is managed by PyTao for this session. Beam
        mode must already be selected; lattice calculations may be paused
        during assignment and are enabled once the new particles are installed.

        """
        self.set_with_initial_particles(particles, {})

    def set_with_initial_particles(
        self, particles: ParticleGroup, values: dict[str, Any]
    ) -> None:
        """
        Set the initial particle distribution and variable values, tracking once.

        Parameters
        ----------
        particles : ParticleGroup
            Initial particle distribution for tracking
        values : dict[str, Any]
            Dictionary of variable names and values to set
        """
        if self.simulator.tao_global()["track_type"] == "beam":
            # drift particles to fixed z and subtract mean t coordinate for bmad compatibility
            particles.drift_to_z()
            particles.z[:] = 0.0
            particles.t[:] -= particles["mean_t"]

            self.simulator.set_initial_particles(particles)

            self.simulator.cmd(f"set beam comb_ds_save = {self.comb_ds_save}")
            # after setting the initial particles, we need to update the comb variables
            # and the model state to reflect the new particle distribution and any changes to output
            # variables that depend on the input beam
            self._set_comb_dump_interval()
            # PyTao installs the beam in single-particle mode; resume tracking.
            self.set({"track_type": "beam", **values})
        else:
            raise ValueError(
                "Cannot set initial_particles when track_type is not 'beam'"
            )

    @property
    def final_particles(self) -> ParticleGroup:
        """final particle distribution after tracking"""
        if self.simulator.tao_global()["track_type"] == "beam":
            return self.simulator.particles(self.end_element)
        else:
            return None

    def reset(self):
        """Restore controls captured before the first write, keeping track_type."""
        logger.info("Resetting model to initial state")
        initial_state = self._get_initial_control_state()
        initial_control_state = {
            name: initial_state[name]
            for name, variable in self.supported_variables.items()
            if not variable.read_only and name != "track_type" and name in initial_state
        }
        self.set(initial_control_state)

    def archive(
        self, archive_path: str | Path, *, include_variable_values: bool = True
    ) -> Path:
        """Write the current model state to a single HDF5 file.

        Set ``include_variable_values=False`` to keep variable metadata without
        reading or storing current values. See ``lume_bmad.utils.archive_model``
        for the archive format and behavior.
        """
        return archive_model(
            self, archive_path, include_variable_values=include_variable_values
        )
