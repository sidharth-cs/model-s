import XCTest

final class SMDSamplingTests: XCTestCase {
    func testPublishedStudentSchedule() {
        XCTAssertEqual(SMDShapeSchedule.sigmas, [0.999, 0.75, 0.5, 0.25, 0])
        XCTAssertEqual(SMDShapeSchedule.initialNoiseScale, 0.999)
        XCTAssertEqual(SMDShapeSchedule.steps.count, 4)
        XCTAssertEqual(SMDShapeSchedule.steps[0].time, 0.001, accuracy: 0.000001)
        XCTAssertEqual(SMDShapeSchedule.steps[0].stepSize, 0.249, accuracy: 0.000001)
        XCTAssertEqual(SMDShapeSchedule.steps[1].time, 0.25, accuracy: 0.000001)
        XCTAssertEqual(SMDShapeSchedule.steps[1].stepSize, 0.25, accuracy: 0.000001)
        XCTAssertEqual(SMDShapeSchedule.steps[2].time, 0.5, accuracy: 0.000001)
        XCTAssertEqual(SMDShapeSchedule.steps[2].stepSize, 0.25, accuracy: 0.000001)
        XCTAssertEqual(SMDShapeSchedule.steps.last?.time, 0.75)
        XCTAssertEqual(SMDShapeSchedule.steps.last?.stepSize, 0.25)
    }

    func testSMDRequiresBothInstalledModels() {
        XCTAssertEqual(ModelID.shape21SMD.baseModel, .shape21)
        XCTAssertEqual(ShapeModel(modelID: .shape21SMD), .v21smd)
        XCTAssertEqual(ShapeModel(legacyRaw: "v21smd"), .v21smd)
        XCTAssertFalse(ModelCatalog.everything.contains(.shape21SMD))

        // Adapter alone without base 2.1 cannot run and opens Models when nothing else is installed.
        let missingBase = ModelChoice.shape(storedRaw: "v21smd", installed: [.shape21SMD], preferred: nil)
        if case .unavailable(let message, let openManager) = missingBase {
            XCTAssertTrue(message.contains("2.1 SMD"), message)
            XCTAssertTrue(message.contains("2.1"), message)
            XCTAssertTrue(openManager)
        } else {
            XCTFail("Expected unavailable when base 2.1 is missing, got \(missingBase)")
        }

        // Adapter alone is skipped when resolving an unset project.
        let unsetOnlyAdapter = ModelChoice.shape(storedRaw: nil, installed: [.shape21SMD], preferred: nil)
        if case .unavailable(_, let openManager) = unsetOnlyAdapter {
            XCTAssertTrue(openManager)
        } else {
            XCTFail("Expected unavailable for unset project with only SMD adapter, got \(unsetOnlyAdapter)")
        }

        // Both installed: runs 2.1 SMD.
        XCTAssertEqual(
            ModelChoice.shape(storedRaw: "v21smd", installed: [.shape21, .shape21SMD], preferred: nil),
            .run(.shape21SMD, persist: false)
        )
    }

    func testSMDSettingsLockStepsToFour() {
        var project = Project(name: "loon")
        project.shapeModel = .v21smd
        XCTAssertEqual(project.resolvedSettings.steps, 4)
        XCTAssertEqual(project.resolvedSettings.guidance, 0.0)

        project.advancedMode = true
        project.steps = 30
        project.guidance = 7.5
        XCTAssertEqual(project.resolvedSettings.steps, 4)
        XCTAssertEqual(project.resolvedSettings.guidance, 0.0)
    }
}
