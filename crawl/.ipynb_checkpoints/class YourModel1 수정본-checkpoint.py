class YourModel1:
    def __init__(self, 
                 pred_len: int, 
                 learning_rate: float = 0.1,  # 템플릿 추가: 학습률 매개변수
                 random_state: int = 42):  # 템플릿 추가: 재현성을 위한 난수 초기화 매개변수
        """
        YourModel1 클래스는 예측 모델을 생성하고 관리합니다.

        Parameters
        ----------
        pred_len : int
            모델이 예측할 길이
        learning_rate : float, optional
            모델 학습 시 사용되는 학습률, 기본값은 0.1
        random_state : int, optional
            난수 초기화를 위한 시드 값, 기본값은 42
        """
        self._pred_len = pred_len
        self._learning_rate = learning_rate
        self._random_state = random_state
        self._model = None  # 템플릿 추가: 초기화 시 모델을 None으로 설정

    def train(self,
              mart: pd.DataFrame):
        """
        모델을 학습합니다.

        Parameters
        ----------
        mart : pd.DataFrame
            모델 학습을 위한 데이터 마트

        Returns
        -------
        None
        """
        ####################################################
        # [템플릿-필수] 모델을 학습하는 코드를 작성해주세요 #
        ####################################################
        # 예시:
        # self._model = SomeModel(learning_rate=self._learning_rate, random_state=self._random_state)
        # self._model.fit(mart)

    def predict(self,
                mart: pd.DataFrame):
        """
        모델을 사용하여 예측을 수행합니다.

        Parameters
        ----------
        mart : pd.DataFrame
            예측을 위한 데이터 마트

        Returns
        -------
        pred : pd.DataFrame
            예측 결과
        """
        ################################################################
        # [템플릿-필수] 모델로 예측하고 예측한 값을 pred에 할당해주세요 #
        ################################################################
        # 예시:
        # pred = self._model.predict(mart)
        # return pred

    def load_model(self, 
                   model_version: str):
        """
        모델을 파일에서 불러옵니다.

        Parameters
        ----------
        model_version : str
            모델 버전 또는 파일 이름

        Returns
        -------
        None
        """
        ###########################################################
        # [템플릿-필수] 모델을 불러와서 self._model에 할당해주세요 #
        ###########################################################
        # 예시:
        # self._model = load_model_from_file(model_version)

    def save_model(self,
                   model_version: str):
        """
        모델을 파일로 저장합니다.

        Parameters
        ----------
        model_version : str
            모델 버전 또는 파일 이름

        Returns
        -------
        None
        """
        ############################################################
        # [템플릿-필수] self.model_path에 self.model을 저장해주세요 #
        ############################################################
        # 예시:
        # save_model_to_file(self._model, self.model_path, model_version)

    @property
    def model_name(self):
        """
        모델의 이름을 반환합니다.

        Returns
        -------
        str
            모델 이름
        """
        return "YOURMODEL1"

    @property
    def model_path(self):
        """
        모델 파일이 저장된 경로를 반환합니다.

        Returns
        -------
        str
            모델 파일 경로
        """
        return os.path.join(REF_PATH, "MODEL", self.model_name)

    @property
    def model(self):
        """
        모델 객체를 반환합니다.

        Returns
        -------
        object
            모델 객체
        """
        return self._model

    @property
    def pred_len(self):
        """
        모델이 예측할 길이를 반환합니다.

        Returns
        -------
        int
            예측 길이
        """
        return self._pred_len

    @property
    def learning_rate(self):
        """
        모델 학습 시 사용되는 학습률을 반환합니다.

        Returns
        -------
        float
            학습률
        """
        return self._learning_rate

    @property
    def random_state(self):
        """
        난수 초기화를 위한 시드 값을 반환합니다.

        Returns
        -------
        int
            난수 초기화 시드 값
        """
        return self._random_state

    @property
    def model_version(self):
        """
        모델의 버전을 반환합니다.

        Returns
        -------
        str
            모델 버전
        """
        return self._model_version  # 템플릿 추가: 모델 버전 속성

    @model_version.setter  # 템플릿 추가: 모델 버전 속성 setter 메서드
    def model_version(self, version: str):
        """
        모델의 버전을 설정합니다.

        Parameters
        ----------
        version : str
            모델 버전 또는 파일 이름
        """
        self._model_version = version  # 템플릿 추가: 모델 버전 속성 업데이트

    @property  # 템플릿 추가: 모델 구성 속성
    def model_config(self):
        """
        모델의 구성을 반환합니다.

        Returns
        -------
        dict
            모델 구성
        """
        return {"learning_rate": self.learning_rate,  # 템플릿 추가: 학습률 포함
                "random_state": self.random_state}  # 템플릿 추가: 난수 초기화 시드 값 포함
