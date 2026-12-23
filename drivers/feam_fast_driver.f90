MODULE FEAM_FastDriver
   USE ISO_C_BINDING
   USE FEAMooring_Types
   USE FEAMooring
   USE NWTC_Library
   IMPLICIT NONE
CONTAINS

   FUNCTION feam_run_trajectory( &
      input_file_c, input_file_len, dt_c, g_c, rho_c, &
      n_steps_c, fair_disp_c, n_ramp_c, n_hold_c, probe_node_c, &
      out_fair_ten_n, out_anch_ten_n, out_node_z, err_msg_c, quiet_c &
   ) RESULT(rc) BIND(C, NAME="feam_run_trajectory")

      CHARACTER(KIND=C_CHAR), INTENT(IN)    :: input_file_c(*)
      INTEGER(C_INT), VALUE,  INTENT(IN)    :: input_file_len
      REAL(C_DOUBLE), VALUE,  INTENT(IN)    :: dt_c
      REAL(C_DOUBLE), VALUE,  INTENT(IN)    :: g_c
      REAL(C_DOUBLE), VALUE,  INTENT(IN)    :: rho_c
      INTEGER(C_INT), VALUE,  INTENT(IN)    :: n_steps_c
      REAL(C_DOUBLE),         INTENT(IN)    :: fair_disp_c(3, n_steps_c)
      INTEGER(C_INT), VALUE,  INTENT(IN)    :: n_ramp_c
      INTEGER(C_INT), VALUE,  INTENT(IN)    :: n_hold_c
      INTEGER(C_INT), VALUE,  INTENT(IN)    :: probe_node_c
      REAL(C_DOUBLE),         INTENT(OUT)   :: out_fair_ten_n(n_steps_c)
      REAL(C_DOUBLE),         INTENT(OUT)   :: out_anch_ten_n(n_steps_c)
      REAL(C_DOUBLE),         INTENT(OUT)   :: out_node_z(n_steps_c)
      CHARACTER(KIND=C_CHAR), INTENT(OUT)   :: err_msg_c(1025)
      INTEGER(C_INT), VALUE,  INTENT(IN)    :: quiet_c
      INTEGER(C_INT)                        :: rc

      TYPE(FEAM_InitInputType)              :: InitInp
      TYPE(FEAM_InitOutputType)             :: InitOut
      TYPE(FEAM_ParameterType)              :: p
      TYPE(FEAM_ContinuousStateType)        :: x
      TYPE(FEAM_DiscreteStateType)          :: xd
      TYPE(FEAM_ConstraintStateType)        :: z
      TYPE(FEAM_OtherStateType)             :: OtherState
      TYPE(FEAM_MiscVarType)                :: misc
      TYPE(FEAM_InputType)                  :: u_arr(1)
      REAL(DbKi)                            :: t_arr(1)
      TYPE(FEAM_OutputType)                 :: y

      INTEGER(IntKi)                        :: ErrStat, ErrStat2
      CHARACTER(1024)                       :: ErrMsg, ErrMsg2
      CHARACTER(1024)                       :: InFile
      INTEGER                               :: i, s, step_g, pidx
      REAL(DbKi)                            :: t_cur, dt_db, alpha

      rc = 0
      ErrStat = ErrID_None
      ErrMsg = ""
      InFile = ""
      DO i = 1, MIN(input_file_len, 1024)
         InFile(i:i) = input_file_c(i)
      END DO

      dt_db = REAL(dt_c, DbKi)
      InitInp%InputFile = TRIM(InFile)
      InitInp%NStepWave = 1
      InitInp%gravity   = REAL(g_c, ReKi)
      InitInp%WtrDens   = REAL(rho_c, ReKi)
      InitInp%PtfmInit  = 0.0_ReKi
      InitInp%RootName  = TRIM(InFile)

      CALL FEAM_Init(InitInp, u_arr(1), p, x, xd, z, OtherState, y, misc, dt_db, InitOut, ErrStat, ErrMsg)
      CALL FEAM_DestroyInitInput(InitInp, ErrStat2, ErrMsg2)
      CALL FEAM_DestroyInitOutput(InitOut, ErrStat2, ErrMsg2)
      IF (ErrStat >= AbortErrLev) THEN
         rc = INT(ErrStat, C_INT)
         CALL copy_err(ErrMsg, err_msg_c)
         CALL cleanup_all()
         RETURN
      END IF

      pidx = MAX(1, MIN(INT(probe_node_c), INT(p%NumElems) + 1))

      u_arr(1)%PtFairleadDisplacement%TranslationDisp = 0.0_ReKi
      t_arr(1) = 0.0_DbKi
      step_g = 0

      ! Linear ramp from static reference (0,0,0) to initial trajectory offset fair_disp_c(:,1)
      IF (n_ramp_c > 0) THEN
         DO s = 1, n_ramp_c
            alpha = REAL(s, DbKi) / REAL(n_ramp_c, DbKi)
            t_cur = REAL(step_g, DbKi) * dt_db
            t_arr(1) = t_cur + dt_db
            u_arr(1)%PtFairleadDisplacement%TranslationDisp(1, 1) = REAL(alpha * fair_disp_c(1, 1), ReKi)
            u_arr(1)%PtFairleadDisplacement%TranslationDisp(2, 1) = REAL(alpha * fair_disp_c(2, 1), ReKi)
            u_arr(1)%PtFairleadDisplacement%TranslationDisp(3, 1) = REAL(alpha * fair_disp_c(3, 1), ReKi)
            CALL FEAM_UpdateStates(t_cur, INT(step_g, IntKi), u_arr, t_arr, p, x, xd, z, OtherState, misc, ErrStat, ErrMsg)
            IF (ErrStat >= AbortErrLev) GOTO 900
            step_g = step_g + 1
         END DO
      END IF

      ! Hold at initial trajectory offset
      IF (n_hold_c > 0) THEN
         DO s = 1, n_hold_c
            t_cur = REAL(step_g, DbKi) * dt_db
            t_arr(1) = t_cur + dt_db
            u_arr(1)%PtFairleadDisplacement%TranslationDisp(1, 1) = REAL(fair_disp_c(1, 1), ReKi)
            u_arr(1)%PtFairleadDisplacement%TranslationDisp(2, 1) = REAL(fair_disp_c(2, 1), ReKi)
            u_arr(1)%PtFairleadDisplacement%TranslationDisp(3, 1) = REAL(fair_disp_c(3, 1), ReKi)
            CALL FEAM_UpdateStates(t_cur, INT(step_g, IntKi), u_arr, t_arr, p, x, xd, z, OtherState, misc, ErrStat, ErrMsg)
            IF (ErrStat >= AbortErrLev) GOTO 900
            step_g = step_g + 1
         END DO
      END IF

      ! Sample 1 (t = 0 of trajectory)
      t_cur = REAL(step_g, DbKi) * dt_db
      u_arr(1)%PtFairleadDisplacement%TranslationDisp(1, 1) = REAL(fair_disp_c(1, 1), ReKi)
      u_arr(1)%PtFairleadDisplacement%TranslationDisp(2, 1) = REAL(fair_disp_c(2, 1), ReKi)
      u_arr(1)%PtFairleadDisplacement%TranslationDisp(3, 1) = REAL(fair_disp_c(3, 1), ReKi)
      CALL FEAM_CalcOutput(t_cur, u_arr(1), p, x, xd, z, OtherState, y, misc, ErrStat, ErrMsg)
      IF (ErrStat >= AbortErrLev) GOTO 900
      out_fair_ten_n(1) = REAL(misc%FAIR_T(1), C_DOUBLE)
      out_anch_ten_n(1) = REAL(misc%ANCH_T(1), C_DOUBLE)
      out_node_z(1)     = REAL(misc%Line_Coordinate(1, pidx, 3), C_DOUBLE)

      ! Main trajectory time loop
      DO i = 1, n_steps_c - 1
         t_cur = REAL(step_g, DbKi) * dt_db
         t_arr(1) = t_cur + dt_db
         u_arr(1)%PtFairleadDisplacement%TranslationDisp(1, 1) = REAL(fair_disp_c(1, i + 1), ReKi)
         u_arr(1)%PtFairleadDisplacement%TranslationDisp(2, 1) = REAL(fair_disp_c(2, i + 1), ReKi)
         u_arr(1)%PtFairleadDisplacement%TranslationDisp(3, 1) = REAL(fair_disp_c(3, i + 1), ReKi)
         CALL FEAM_UpdateStates(t_cur, INT(step_g, IntKi), u_arr, t_arr, p, x, xd, z, OtherState, misc, ErrStat, ErrMsg)
         IF (ErrStat >= AbortErrLev) GOTO 900
         CALL FEAM_CalcOutput(t_arr(1), u_arr(1), p, x, xd, z, OtherState, y, misc, ErrStat, ErrMsg)
         IF (ErrStat >= AbortErrLev) GOTO 900
         out_fair_ten_n(i + 1) = REAL(misc%FAIR_T(1), C_DOUBLE)
         out_anch_ten_n(i + 1) = REAL(misc%ANCH_T(1), C_DOUBLE)
         out_node_z(i + 1)     = REAL(misc%Line_Coordinate(1, pidx, 3), C_DOUBLE)
         step_g = step_g + 1
      END DO

      err_msg_c(1) = C_NULL_CHAR
      CALL cleanup_all()
      RETURN

900   CONTINUE
      rc = INT(ErrStat, C_INT)
      CALL copy_err(ErrMsg, err_msg_c)
      CALL cleanup_all()
      RETURN

   CONTAINS
      SUBROUTINE copy_err(msg_f, msg_c)
         CHARACTER(*), INTENT(IN)             :: msg_f
         CHARACTER(KIND=C_CHAR), INTENT(OUT)  :: msg_c(1025)
         INTEGER :: k, nlen
         nlen = MIN(LEN_TRIM(msg_f), 1024)
         DO k = 1, nlen
            msg_c(k) = msg_f(k:k)
         END DO
         msg_c(nlen + 1) = C_NULL_CHAR
      END SUBROUTINE copy_err

      SUBROUTINE cleanup_all()
         INTEGER(IntKi) :: es
         CHARACTER(1024) :: em
         CALL FEAM_End(u_arr(1), p, x, xd, z, OtherState, y, misc, es, em)
      END SUBROUTINE cleanup_all

   END FUNCTION feam_run_trajectory

END MODULE FEAM_FastDriver
